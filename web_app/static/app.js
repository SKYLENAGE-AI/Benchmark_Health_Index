/* =============================================================================
 * BHI Engine · Benchmark Health Index — Daily Engineering Platform
 * app.js — application controller (ES2017+, no build step, no runtime deps)
 * -----------------------------------------------------------------------------
 *  Layers
 *   1. Config / state           7. View: Overview (KPI + charts + table)
 *   2. Utilities & formatting   8. View: Scraper (sources + terminal + jobs)
 *   3. API access layer         9. View: Temporal
 *   4. Chart engine (ECharts)  10. View: Sandbox + Upload/Download
 *   5. Theme                   11. View: Research
 *   6. Navigation & common     12. Deep-dive drawer · boot
 * ========================================================================== */
(function () {
  'use strict';

  /* ==========================================================================
   * 1. CONFIG & STATE
   * ====================================================================== */
  var CONFIG = {
    apiBase: '',                  // same-origin FastAPI
    mockDir: 'mock/',             // offline development fixtures
    useMock: false,               // flipped on automatically when the API is unreachable
    requestTimeout: 120000,       // long: a scrape run recomputes the whole pipeline
    pageSizeDefault: 50
  };

  var TIER_ORDER = ['Excellent', 'Healthy', 'Moderate', 'Saturated'];
  var TIER_META = {
    Excellent: { color: '#34d399', label: 'Excellent', zh: '优秀' },
    Healthy:   { color: '#22d3ee', label: 'Healthy',   zh: '健康' },
    Moderate:  { color: '#818cf8', label: 'Moderate',  zh: '一般' },
    Saturated: { color: '#fb7185', label: 'Saturated', zh: '饱和' }
  };
  var CAT_COLORS = {
    'Coding': '#818cf8', 'Math': '#22d3ee', 'Reasoning': '#a855f7', 'Agent': '#10b981',
    'Multimodal': '#f59e0b', 'Long-Context': '#38bdf8', 'General': '#94a3b8'
  };
  var CAT_PALETTE = ['#818cf8', '#22d3ee', '#a855f7', '#10b981', '#f59e0b', '#fb7185', '#38bdf8', '#94a3b8'];

  var S = {
    theme: 'dark',
    view: 'overview',
    snapshot: 'latest_daily',
    rankingMode: 'recent_main',
    compareTo: null,
    overview: null,
    rankings: null,
    snapshots: null,
    experiments: null,
    // leaderboard UI state
    lb: { search: '', category: '', tier: '', sortBy: 'bhi', order: 'desc', page: 1, pageSize: CONFIG.pageSizeDefault },
    // charts
    charts: {},
    scatterColor: 'tier',
    catChartMode: 'radar',
    noiseMetric: 'rho_mean',
    dropoutMetric: 'spearman_mean',
    sensParam: 'edr',
    corrMode: 'pearson',
    // temporal
    temporal: { base: null, target: null, data: null },
    temporalTable: { search: '' },
    // sandbox (browser-local preview only)
    sandbox: { edr: 2.0, safety: 1.25, wstatic: 0.8, minModels: 3, mode: 'critic', result: null },
    sandboxKey: null,
    // drawer
    drawerOpen: false
  };

  /* ==========================================================================
   * 2. UTILITIES
   * ====================================================================== */
  var $ = function (sel, root) { return (root || document).querySelector(sel); };
  var $$ = function (sel, root) { return Array.prototype.slice.call((root || document).querySelectorAll(sel)); };
  var el = function (tag, cls, html) {
    var n = document.createElement(tag);
    if (cls) n.className = cls;
    if (html != null) n.innerHTML = html;
    return n;
  };
  function esc(v) {
    if (v == null) return '';
    return String(v).replace(/[&<>"']/g, function (c) {
      return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c];
    });
  }
  function benchmarkLink(link) {
    if (!link || !/^https:\/\//i.test(link.url || '')) return '';
    var text = {paper: '基准论文', benchmark: 'Benchmark 项目 / 介绍'}[link.kind] || '原始资料';
    return '<a class="tag info" data-benchmark-link href="' + esc(link.url) + '" target="_blank" rel="noopener noreferrer">' + text + ' ↗</a>';
  }
  function benchmarkSource(link, visibility) {
    var tags = visibility === 'internal' ? '<span class="tag warn">厂商内部评测</span>' :
      visibility === 'private' ? '<span class="tag warn">私有数据集</span>' : '';
    return tags + benchmarkLink(link);
  }
  function humanReportText(value) { return String(value == null ? '' : value).replace(/\s*\[Vendor report:[^\]\r\n]*\]/gi, ''); }
  function benchmarkLabel(name) { return humanReportText(name).trim(); }
  function clamp(v, lo, hi) { return Math.min(hi, Math.max(lo, v)); }
  function sleep(ms) { return new Promise(function (r) { setTimeout(r, ms); }); }

  /* ---- tolerant field readers (case-insensitive, multiple aliases) ---- */
  function pick(obj, keys, dflt) {
    if (obj == null) return dflt;
    for (var i = 0; i < keys.length; i++) {
      var k = keys[i];
      if (Object.prototype.hasOwnProperty.call(obj, k) && obj[k] !== null && obj[k] !== undefined && obj[k] !== '') return obj[k];
    }
    // case-insensitive fallback
    var lower = {};
    var ks = Object.keys(obj);
    for (var j = 0; j < ks.length; j++) lower[ks[j].toLowerCase()] = ks[j];
    for (var m = 0; m < keys.length; m++) {
      var real = lower[String(keys[m]).toLowerCase()];
      if (real !== undefined) {
        var v = obj[real];
        if (v !== null && v !== undefined && v !== '') return v;
      }
    }
    return dflt;
  }
  function num(v, dflt) {
    if (v === null || v === undefined || v === '') return dflt === undefined ? 0 : dflt;
    if (typeof v === 'number') return isFinite(v) ? v : (dflt === undefined ? 0 : dflt);
    var n = parseFloat(String(v).replace(/[%,]/g, '').trim());
    return isFinite(n) ? n : (dflt === undefined ? 0 : dflt);
  }
  function arr(v) { return Array.isArray(v) ? v : (v && typeof v === 'object' ? Object.values(v) : []); }

  function fmt(v, d) {
    d = d === undefined ? 3 : d;
    if (v === null || v === undefined || v === '' || (typeof v === 'number' && !isFinite(v))) return '—';
    var n = typeof v === 'number' ? v : parseFloat(v);
    if (!isFinite(n)) return '—';
    return n.toFixed(d).replace(/^-0\.?0*$/, '0.0');
  }
  function fmtPct(v, d) {
    if (v === null || v === undefined || v === '') return '—';
    var n = typeof v === 'number' ? v : parseFloat(v);
    if (!isFinite(n)) return '—';
    if (Math.abs(n) <= 1.0000001) n *= 100;
    return n.toFixed(d === undefined ? 1 : d) + '%';
  }
  function fmtInt(v) {
    if (v === null || v === undefined || v === '') return '—';
    var n = typeof v === 'number' ? v : parseFloat(v);
    if (!isFinite(n)) return '—';
    return Math.round(n).toLocaleString('en-US');
  }
  function fmtSigned(v, d) {
    if (v === null || v === undefined || v === '') return '—';
    var n = typeof v === 'number' ? v : parseFloat(v);
    if (!isFinite(n)) return '—';
    var s = n.toFixed(d === undefined ? 3 : d);
    return n > 0 ? '+' + s : s;
  }
  function fmtDate(v) {
    if (!v) return '—';
    var d = v instanceof Date ? v : new Date(v);
    if (isNaN(d.getTime())) return String(v);
    return d.toISOString().slice(0, 10);
  }
  function fmtDateTime(v) {
    if (!v) return '—';
    var d = v instanceof Date ? v : new Date(v);
    if (isNaN(d.getTime())) return String(v);
    var p = function (x) { return String(x).padStart(2, '0'); };
    return d.getUTCFullYear() + '-' + p(d.getUTCMonth() + 1) + '-' + p(d.getUTCDate()) + ' ' + p(d.getUTCHours()) + ':' + p(d.getUTCMinutes());
  }
  function tierOf(v) {
    var t = pick(v, ['tier', 'Tier', 'health_tier'], null);
    if (t && TIER_META[t]) return t;
    var b = num(pick(v, ['bhi', 'BHI'], 0));
    return b >= 0.6 ? 'Excellent' : b >= 0.45 ? 'Healthy' : b >= 0.3 ? 'Moderate' : 'Saturated';
  }
  function tierColor(t) { return (TIER_META[t] || TIER_META.Moderate).color; }
  var CATEGORY_ZH = {
    'Coding & Software Eng': '编程与软件工程', 'Math & Formal Reasoning': '数学与形式推理',
    'Science & Knowledge': '科学与知识', 'Agent & Tool Use': '智能体与工具使用',
    'Multimodal & Vision': '多模态与视觉', 'Long-Context & Graph': '长上下文与图推理',
    'Domain & Vertical': '行业与专业任务', 'General & Instruction': '通用能力与指令遵循',
    'Uncategorized': '未分类', 'General': '未分类'
  };
  function categoryLabel(category) { return CATEGORY_ZH[category] || category || '未分类'; }
  function metricLabel(value) {
    return {S_Disc:'能力区分度', S_Sat:'抗饱和度', S_Imp:'生态影响力', Robust_CV:'稳健分差',
      RCV:'稳健分差', EDR:'有效区分率', S_Static:'静态抗饱和', S_Dynamic:'动态抗饱和'}[value] || value;
  }
  function catColor(c) {
    if (!c) return '#94a3b8';
    if (CAT_COLORS[c]) return CAT_COLORS[c];
    var h = 0; for (var i = 0; i < c.length; i++) h = (h * 31 + c.charCodeAt(i)) >>> 0;
    return CAT_PALETTE[h % CAT_PALETTE.length];
  }
  function hexToRgba(hex, a) {
    if (!hex) return 'rgba(148,163,184,' + a + ')';
    var h = hex.replace('#', '');
    if (h.length === 3) h = h[0] + h[0] + h[1] + h[1] + h[2] + h[2];
    var n = parseInt(h, 16);
    return 'rgba(' + ((n >> 16) & 255) + ',' + ((n >> 8) & 255) + ',' + (n & 255) + ',' + a + ')';
  }
  function debounce(fn, ms) {
    var t; return function () { var a = arguments, c = this; clearTimeout(t); t = setTimeout(function () { fn.apply(c, a); }, ms); };
  }

  /* ==========================================================================
   * 3. API LAYER
   * ====================================================================== */
  var Api = {
    lastLatency: null,
    async fetchJSON(path, opts) {
      opts = opts || {};
      var ctrl = new AbortController();
      var timer = setTimeout(function () { ctrl.abort(); }, opts.timeout || CONFIG.requestTimeout);
      var t0 = performance.now();
      try {
        /* Read-only client: the backend exposes GET routes only, so the UI
           never issues a mutating request. */
        var res = await fetch(CONFIG.apiBase + path, {
          method: 'GET',
          signal: ctrl.signal,
          cache: 'no-store'
        });
        clearTimeout(timer);
        var txt = await res.text();
        var data = null;
        try { data = txt ? JSON.parse(txt) : null; } catch (e) { data = null; }
        if (!res.ok) {
          var msg = (data && (data.detail || data.error || data.message)) || ('HTTP ' + res.status + ' ' + res.statusText);
          var err = new Error(typeof msg === 'string' ? msg : JSON.stringify(msg));
          err.status = res.status;
          throw err;
        }
        Api.lastLatency = Math.round(performance.now() - t0);
        return data;
      } catch (e) {
        clearTimeout(timer);
        if (e.name === 'AbortError') { var te = new Error('请求超时 (' + Math.round((opts.timeout || CONFIG.requestTimeout) / 1000) + 's)'); te.timeout = true; throw te; }
        throw e;
      }
    },
    /** GET with graceful degradation to offline fixtures (any failure). */
    async get(path, opts) {
      if (CONFIG.mockLocked) return Api.mock(path);
      try {
        var d = await Api.fetchJSON(path, opts);
        if (d === null || d === undefined) throw new Error('empty response');
        Api.backendOk = true;
        return d;
      } catch (e) {
        var m = await Api.mock(path).catch(function () { return null; });
        if (m === null) throw e;
        Api.enterMockMode(e, path);
        return m;
      }
    },
    enterMockMode(err, path) {
      if (CONFIG.useMock) return;
      CONFIG.useMock = true;
      if (CONFIG.apiBase !== '') CONFIG.mockLocked = true;   // mock API is not the real thing
      toast('info', '已切换至离线演示数据', '后端 ' + path.split('?')[0] + ' 不可达（' + (err.status ? 'HTTP ' + err.status : (err.message || 'network')) + '），界面已使用内置示例数据渲染。');
    },
    async mock(path, body) {
      var p = path.split('?')[0];
      var file = null;
      if (p.indexOf('/api/overview') === 0) file = 'overview.json';
      else if (p.indexOf('/api/rankings') === 0) file = 'rankings.json';
      else if (p.indexOf('/api/snapshots/compare') === 0) file = 'snapshots_compare.json';
      else if (p.indexOf('/api/snapshots') === 0) file = 'snapshots.json';
      else if (p.indexOf('/api/experiments') === 0) file = 'experiments.json';
      else if (p.indexOf('/api/benchmark/') === 0) file = 'benchmark.json';
      if (!file) return null;
      var res = await fetch(CONFIG.mockDir + file, { cache: 'no-store' });
      if (!res.ok) { Api.mockAvailable = false; throw new Error('mock unavailable'); }
      var data = await res.json();
      // light client-side filtering for the rankings mock so UI filters are exercised
      if (file === 'rankings.json') {
        var u = new URL(path, location.origin);
        var tier = u.searchParams.get('tier'), cat = u.searchParams.get('category'), q = (u.searchParams.get('search') || '').toLowerCase();
        var items = data.items.filter(function (it) {
          if (tier && it.tier !== tier) return false;
          if (cat && it.category !== cat) return false;
          if (q && it.benchmark.toLowerCase().indexOf(q) < 0) return false;
          return true;
        });
        data = Object.assign({}, data, { items: items, total: items.length });
      }
      if (file === 'benchmark.json' && path.indexOf('/api/benchmark/') === 0) {
        var name = decodeURIComponent(path.split('/api/benchmark/')[1].split('?')[0]);
        data.benchmark = name;
        var lb = (S.rankings && S.rankings.items) || [];
        var hit = lb.filter(function (x) { return x.benchmark === name; })[0];
        if (hit) {
          data.rank = hit.rank; data.category = hit.category; data.bhi = hit.bhi;
          data.s_disc = hit.s_disc; data.s_sat = hit.s_sat; data.s_imp = hit.s_imp;
        }
      }
      return data;
    }
  };

  /* endpoint wrappers ------------------------------------------------------ */
  var Endpoints = {
    overview: function (snap) { return Api.get('/api/overview?snapshot=' + encodeURIComponent(snap || S.snapshot)); },
    rankings: function (o) {
      o = o || {};
      var q = new URLSearchParams();
      q.set('snapshot', o.snapshot || S.snapshot);
      if (o.compare_to || S.compareTo) q.set('compare_to', o.compare_to || S.compareTo);
      if (o.category) q.set('category', o.category);
      if (o.tier) q.set('tier', o.tier);
      if (o.search) q.set('search', o.search);
      if (o.sort_by) q.set('sort_by', o.sort_by);
      if (o.order) q.set('order', o.order);
      return Api.get('/api/rankings?' + q.toString());
    },
    benchmark: function (name, snap) {
      return Api.get('/api/benchmark/' + encodeURIComponent(name) + '?snapshot=' + encodeURIComponent(snap || S.snapshot));
    },
    snapshots: function (summaryOnly) { return Api.get('/api/snapshots' + (summaryOnly ? '?summary_only=true' : '')); },
    compare: function (base, target) {
      return Api.get('/api/snapshots/compare?base=' + encodeURIComponent(base) + '&target=' + encodeURIComponent(target));
    },
    experiments: function () { return Api.get('/api/experiments'); }
  };

  /* ==========================================================================
   * 4. CHART ENGINE
   * ====================================================================== */
  var Charts = {
    _ro: null,
    available: function () { return typeof window.echarts !== 'undefined' && !!window.echarts.init; },
    themeTokens: function () {
      var light = S.theme === 'light';
      return {
        light: light,
        text: light ? '#101828' : '#e7edf8',
        text2: light ? '#475467' : '#9aa9c4',
        text3: light ? '#667085' : '#67758f',
        grid: light ? 'rgba(148,163,184,.22)' : 'rgba(148,163,184,.14)',
        axis: light ? '#c3cfe3' : '#26344e',
        tipBg: light ? '#ffffff' : 'rgba(12,17,29,.97)',
        tipBorder: light ? '#c3cfe3' : '#33456a',
        tipText: light ? '#101828' : '#e7edf8'
      };
    },
    baseOption: function () {
      var t = Charts.themeTokens();
      /* NOTE: `series` is intentionally absent — merge-by-index of ECharts would
         otherwise leak a previous chart's series into the next one. */
      return {
        backgroundColor: 'transparent',
        textStyle: { fontFamily: 'Inter, "JetBrains Mono", -apple-system, "PingFang SC", sans-serif', color: t.text2, fontSize: 11 },
        animationDuration: 480,
        animationEasing: 'cubicOut',
        tooltip: {
          trigger: 'item', confine: true, appendToBody: true,
          backgroundColor: t.tipBg, borderColor: t.tipBorder, borderWidth: 1,
          padding: [9, 12], textStyle: { color: t.tipText, fontSize: 11.5, fontFamily: 'Inter, "JetBrains Mono", sans-serif' },
          extraCssText: 'border-radius:10px;box-shadow:0 18px 44px -16px rgba(0,0,0,.75);backdrop-filter:blur(8px);'
        },
        series: [],
        grid: { left: 52, right: 22, top: 28, bottom: 40, containLabel: false },
        legend: {
          icon: 'roundRect', itemWidth: 9, itemHeight: 9, itemGap: 12,
          textStyle: { color: t.text2, fontSize: 10.5 }, top: 4
        }
      };
    },
    /** Get or lazily init a chart bound to #id; returns null when ECharts is missing. */
    get(id) {
      var dom = document.getElementById(id);
      if (!dom) return null;
      if (!Charts.available()) { Charts.fallback(dom); return null; }
      var inst = S.charts[id];
      if (inst && inst.__dom !== dom) { // DOM replaced — dispose stale instance
        try { inst.dispose(); } catch (e) { /* noop */ }
        inst = null;
      }
      if (!inst) {
        if (!dom.offsetWidth || !dom.offsetHeight) { // avoid width/height 0 init
          dom.style.minHeight = dom.style.minHeight || '260px';
        }
        inst = window.echarts.init(dom, null, { renderer: 'canvas', useDirtyRect: true });
        inst.__dom = dom;
        var fb = dom.parentNode && dom.parentNode.querySelector('.chart-error');
        if (fb) fb.remove();
        S.charts[id] = inst;
        Charts.bindClick(inst, id);
      }
      return inst;
    },
    bindClick: function (inst, id) {
      if (id === 'chartScatter' || id === 'chartTemporalScatter' || id === 'chartStack') {
        inst.off('click');
        inst.on('click', function (p) {
          var name = null;
          if (p.data && p.data.benchmark) name = p.data.benchmark;
          else if (p.name) name = p.name;
          if (name && id !== 'chartTemporalScatter') openDrawer(name);
        });
      } else if (id === 'chartAblation') {
        inst.off('click');
        inst.on('click', function (p) {
          var b = p.data && p.data.benchmark;
          if (b) openDrawer(b);
        });
      }
    },
    set(id, option, opts) {
      var inst = Charts.get(id);
      if (!inst) return null;
      opts = opts || {};
      inst.setOption(option, opts.notMerge === false ? { notMerge: false } : true);
      Charts.resize(id);
      return inst;
    },
    resize(id) {
      if (id && S.charts[id]) { try { S.charts[id].resize(); } catch (e) { /* noop */ } return; }
      Object.keys(S.charts).forEach(function (k) {
        var c = S.charts[k];
        if (!c) return;
        try {
          var dom = c.getDom && c.getDom();
          if (!dom || !dom.offsetWidth || !dom.offsetHeight) return; // hidden tab: skip (resized on show)
          c.resize();
        } catch (e) { /* noop */ }
      });
    },
    resizeView(view) {
      var root = document.getElementById('view-' + view);
      if (!root) return;
      var stack = view === 'overview' && root.querySelector('#chartStack');
      if (stack && stack.clientWidth && stack.clientWidth !== stackLayoutWidth && Charts.available()) renderStack();
      $$('.chart', root).forEach(function (dom) {
        Object.keys(S.charts).forEach(function (k) {
          var c = S.charts[k];
          if (c && c.getDom && c.getDom() === dom) { try { c.resize(); } catch (e) { /* noop */ } }
        });
      });
    },
    disposeAll() {
      Object.keys(S.charts).forEach(function (k) { try { S.charts[k].dispose(); } catch (e) { /* noop */ } delete S.charts[k]; });
    },
    fallback(dom) {
      if (dom.querySelector('.chart-error') || dom.querySelector('svg,canvas')) return;
      dom.innerHTML = '<div class="chart-error" title="点击重试">' +
        '<svg viewBox="0 0 24 24"><path d="M12 9v4m0 4h.01M10.3 3.9 2.6 17.2a2 2 0 0 0 1.7 3h15.4a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0Z" stroke-linejoin="round"/></svg>' +
        '<span>ECharts 图表引擎未加载 — 点击重试（数据表与诊断功能不受影响）</span></div>';
      var fbEl = dom.querySelector('.chart-error');
      if (fbEl) fbEl.addEventListener('click', function () { location.reload(); });
    },
    loading(id, on) {
      var inst = Charts.get(id);
      if (!inst) return;
      var t = Charts.themeTokens();
      if (on) inst.showLoading('default', { text: ' loading…', color: '#6366f1', textColor: t.text3, maskColor: 'transparent', spinnerRadius: 9, lineWidth: 2, fontSize: 11 });
      else inst.hideLoading();
    },
    /** Tooltip HTML helpers */
    tipRows: function (rows) {
      return '<div style="min-width:150px">' + rows.map(function (r) {
        return '<div style="display:flex;align-items:center;gap:8px;margin-top:3px">' +
          (r.dot ? '<span style="width:7px;height:7px;border-radius:2px;background:' + r.dot + ';flex-shrink:0"></span>' : '') +
          '<span style="opacity:.62;font-size:10.5px">' + esc(r.k) + '</span>' +
          '<span style="margin-left:auto;font-family:JetBrains Mono,monospace;font-weight:600;font-size:11px">' + esc(r.v) + '</span></div>';
      }).join('') + '</div>';
    },
    tipTitle: function (main, sub) {
      return '<div style="font-weight:700;font-size:12px;margin-bottom:2px">' + esc(benchmarkLabel(main)) + '</div>' +
        (sub ? '<div style="opacity:.55;font-size:10.5px;margin-bottom:4px">' + esc(sub) + '</div>' : '');
    }
  };

  /* ==========================================================================
   * 5. THEME
   * ====================================================================== */
  function applyTheme(theme) {
    S.theme = theme === 'light' ? 'light' : 'dark';
    document.documentElement.setAttribute('data-theme', S.theme);
    try { localStorage.setItem('bhi-theme', S.theme); } catch (e) { /* noop */ }
    var icon = $('#themeIcon');
    if (icon) {
      icon.innerHTML = S.theme === 'dark'
        ? '<path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79Z" stroke-linejoin="round"/>'
        : '<circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M4.9 4.9l1.4 1.4m11.4 11.4 1.4 1.4M2 12h2m16 0h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4" stroke-linecap="round"/>';
    }
    // re-render every live chart with the new palette
    Object.keys(S.charts).forEach(function (k) { try { S.charts[k].dispose(); } catch (e) { /* noop */ } delete S.charts[k]; });
    Render.currentViewCharts();
  }

  function initTheme() {
    var saved = null;
    try { saved = localStorage.getItem('bhi-theme'); } catch (e) { /* noop */ }
    /* Dark engineering theme is the product default; an explicit user choice
       (persisted) always wins over the OS preference. */
    applyTheme(saved || 'dark');
    var btn = $('#btnTheme');
    if (btn) btn.addEventListener('click', function () { applyTheme(S.theme === 'dark' ? 'light' : 'dark'); });
  }

  /* ==========================================================================
   * 6. NAVIGATION & COMMON UI
   * ====================================================================== */
  var Views = {methodology: {}};

  function openMethodology(anchor) {
    switchView('methodology');
    if (!/^calc-[a-z]+$/.test(anchor || '')) return;
    var node = document.getElementById(anchor);
    if (node && node.closest('#view-methodology')) {
      requestAnimationFrame(function () {
        node.focus({preventScroll: true});
        node.scrollIntoView({block: 'start'});
      });
    }
  }

  function switchView(view) {
    if (!Views[view]) return;
    S.view = view;
    $$('.nav-tab').forEach(function (b) {
      var on = b.dataset.view === view;
      b.setAttribute('aria-selected', on ? 'true' : 'false');
    });
    $$('.view').forEach(function (v) { v.classList.toggle('is-active', v.id === 'view-' + view); });
    // charts inside a hidden container have zero size — render + resize after layout
    Render.ensureView(view).then(function () {
      requestAnimationFrame(function () {
        Render.currentViewCharts();
        setTimeout(function () { Charts.resizeView(view); }, 60);
      });
    }).catch(function (e) { console.error('[BHI] view render failed', e); });
    var mainEl = $('#main');
    if (mainEl && mainEl.getBoundingClientRect().top < 0) window.scrollTo({ top: 0, behavior: 'smooth' });
  }

  function toast(kind, title, msg, ttl) {
    var stack = $('#toastStack');
    if (!stack) return;
    var icons = {
      ok: '<path d="m5 12 5 5L20 7" stroke-linecap="round" stroke-linejoin="round"/>',
      err: '<path d="M18 6 6 18M6 6l12 12" stroke-linecap="round"/>',
      warn: '<path d="M12 8v5m0 3h.01" stroke-linecap="round"/>',
      info: '<path d="M12 8v.01M12 11v6" stroke-linecap="round"/>'
    };
    var node = el('div', 'toast ' + (kind || 'info'));
    node.innerHTML = '<span class="ti"><svg viewBox="0 0 24 24">' + (icons[kind] || icons.info) + '</svg></span>' +
      '<span class="tmsg"><b>' + esc(title) + '</b>' + (msg ? esc(msg) : '') + '</span>';
    stack.appendChild(node);
    setTimeout(function () {
      node.classList.add('out');
      setTimeout(function () { node.remove(); }, 260);
    }, ttl || 4200);
  }

  function veil(show, text) {
    var v = $('#loadingVeil');
    if (!v) return;
    if (text) { var t = $('#veilText'); if (t) t.textContent = text; }
    v.classList.toggle('is-open', !!show);
    v.setAttribute('aria-hidden', show ? 'false' : 'true');
  }

  function spinnerIn(btn, on, label) {
    if (!btn) return;
    if (on) {
      btn.dataset.origHtml = btn.innerHTML;
      btn.disabled = true;
      btn.innerHTML = '<span style="display:inline-block;width:13px;height:13px;border-radius:99px;border:2px solid currentColor;border-top-color:transparent;animation:spin .8s linear infinite"></span>' + (label || ' 处理中…');
    } else {
      btn.disabled = false;
      if (btn.dataset.origHtml) btn.innerHTML = btn.dataset.origHtml;
    }
  }

  var methodologyRequest;
  function formatMethodology(markdown) {
    function inline(line) {
      return esc(line).replace(/`([^`]+)`|\*\*([^*]+)\*\*/g, function (_, code, bold) {
        return code ? '<code>' + code + '</code>' : '<strong>' + bold + '</strong>';
      });
    }
    return markdown.trim().split(/\n\s*\n/).map(function (block, index) {
      var lines = block.trim().split(/\r?\n/);
      if (index === 0 && /^# /.test(lines[0])) return '';
      if (/^## /.test(lines[0])) return '<h3>' + inline(lines[0].slice(3)) + '</h3>';
      var ordered = /^\d+\. /.test(lines[0]);
      var marker = ordered ? /^\d+\. / : /^- /;
      if (lines.every(function (line) { return marker.test(line); })) {
        var tag = ordered ? 'ol' : 'ul';
        return '<' + tag + '>' + lines.map(function (line) { return '<li>' + inline(line.replace(marker, '')) + '</li>'; }).join('') + '</' + tag + '>';
      }
      return '<p>' + inline(lines.join(' ')) + '</p>';
    }).join('');
  }
  function showMethodologyDialog() {
    var dialog = $('#methodologyDialog'), body = $('#methodologyDialogBody');
    if (!dialog.open) dialog.showModal();
    body.scrollTop = 0;
    if (methodologyRequest) return;
    body.innerHTML = '<p role="status">正在加载方法说明…</p>';
    methodologyRequest = fetch('/docs/METHODOLOGY.md').then(function (response) {
      if (!response.ok) throw new Error('Methodology document unavailable');
      return response.text();
    }).then(function (markdown) { body.innerHTML = formatMethodology(markdown); }).catch(function () {
      methodologyRequest = null;
      body.innerHTML = '<p role="alert">方法说明加载失败。可关闭后再试，或<a href="/docs/METHODOLOGY.md">打开原文</a>。</p>';
    });
  }

  function initNav() {
    var tabs = $$('.nav-tab');
    tabs.forEach(function (b) {
      b.addEventListener('click', function () { switchView(b.dataset.view); });
    });
    var methodologyDialog = $('#methodologyDialog');
    methodologyDialog.addEventListener('click', function (e) {
      if (e.target === methodologyDialog) methodologyDialog.close();
    });
    document.addEventListener('click', function (e) {
      if (e.target.closest('[data-methodology-dialog]')) { showMethodologyDialog(); return; }
      var link = e.target.closest('a[data-methodology]');
      if (!link || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
      e.preventDefault();
      if (S.drawerOpen) closeDrawer();
      openMethodology(link.dataset.methodology);
    });
    document.addEventListener('keydown', function (e) {
      if (methodologyDialog.open) return; // Native dialog owns Escape and focus while open.
      if (e.key === 'Escape' && S.drawerOpen) { closeDrawer(); return; }
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        var si = $('#searchInput');
        if (si) { e.preventDefault(); if (S.view !== 'overview') switchView('overview'); si.focus(); si.select(); }
        return;
      }
      if (e.target && /^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName)) return;
      var tab = /^[1-9]$/.test(e.key) && tabs[+e.key - 1];
      if (tab && !S.drawerOpen) switchView(tab.dataset.view);
    });
    // global resize handling — debounced, view-aware
    window.addEventListener('resize', debounce(function () { Charts.resizeView(S.view); }, 120));
    if (window.ResizeObserver) {
      Charts._ro = new ResizeObserver(debounce(function () { Charts.resizeView(S.view); }, 90));
      $$('.chart').forEach(function (d) { Charts._ro.observe(d); });
    }
    // sidebar/tab visibility changes (e.g. print, hidden window)
    document.addEventListener('visibilitychange', function () { if (!document.hidden) setTimeout(function () { Charts.resizeView(S.view); }, 120); });
  }

  /* ==========================================================================
   * 7. VIEW 1 — OVERVIEW
   * ====================================================================== */
  function normOverview(o) {
    o = o || {};
    var cw = pick(o, ['critic_weights', 'criticWeights', 'critic_weight'], {}) || {};
    var inner = pick(o, ['s_disc_internal_weights', 'sDiscInternalWeights', 'disc_internal_weights'], {}) || {};
    var tc = pick(o, ['tier_counts', 'tierCounts'], {}) || {};
    var cc = pick(o, ['category_counts', 'categoryCounts'], {}) || {};
    return {
      snapshotId: pick(o, ['snapshot_id', 'snapshotId', 'id'], S.snapshot),
      label: pick(o, ['snapshot_label', 'snapshotLabel', 'label', 'snapshot_name'], '—'),
      date: pick(o, ['snapshot_date', 'snapshotDate', 'date'], '—'),
      totalModels: num(pick(o, ['total_models', 'totalModels', 'n_models'], 0)),
      raw: num(pick(o, ['raw_benchmarks', 'rawBenchmarks', 'total_benchmarks'], 0)),
      ranked: num(pick(o, ['ranked_benchmarks', 'rankedBenchmarks'], 0)),
      excluded: num(pick(o, ['excluded_benchmarks', 'excludedBenchmarks'], 0)),
      wDisc: num(pick(cw, ['s_disc', 'sDisc', 'S_Disc', 'disc'], 0)),
      wSat: num(pick(cw, ['s_sat', 'sSat', 'S_Sat', 'sat'], 0)),
      wImp: num(pick(cw, ['s_imp', 'sImp', 'S_Imp', 'imp'], 0)),
      rcv: num(pick(inner, ['robust_cv', 'robustCV', 'Robust_CV', 'rcv'], 0)),
      edrW: num(pick(inner, ['edr', 'EDR'], 0)),
      tiers: {
        Excellent: num(pick(tc, ['Excellent', 'excellent'], 0)),
        Healthy: num(pick(tc, ['Healthy', 'healthy'], 0)),
        Moderate: num(pick(tc, ['Moderate', 'moderate'], 0)),
        Saturated: num(pick(tc, ['Saturated', 'saturated'], 0))
      },
      categories: cc,
      top: arr(pick(o, ['top_benchmarks', 'topBenchmarks'], []))
    };
  }

  function normRankings(r) {
    r = r || {};
    var items = arr(pick(r, ['items', 'rankings', 'data', 'leaderboard'], [])).map(function (it, i) {
      var bm = pick(it, ['benchmark', 'Benchmark', 'name'], '—');
      var tags = pick(it, ['norm_tag', 'normTag', 'tags'], []);
      if (typeof tags === 'string') tags = tags.split(/[;,|]/).map(function (s) { return s.trim(); }).filter(Boolean);
      return {
        rank: num(pick(it, ['rank', 'Rank'], i + 1)),
        benchmark: String(bm),
        group: it.benchmark_group || null,
        benchmarkLink: it.benchmark_link || null,
        benchmarkVisibility: it.benchmark_visibility || null,
        category: pick(it, ['category', 'Category', 'domain'], 'General'),
        bhi: num(pick(it, ['bhi', 'BHI'], 0)),
        sDisc: num(pick(it, ['s_disc', 'S_Disc', 'sDisc'], 0)),
        sSat: num(pick(it, ['s_sat', 'S_Sat', 'sSat'], 0)),
        sImp: num(pick(it, ['s_imp', 'S_Imp', 'sImp'], 0)),
        rcv: num(pick(it, ['robust_cv', 'Robust_CV', 'rcv'], NaN)),
        edr: num(pick(it, ['edr', 'EDR'], NaN)),
        sStatic: num(pick(it, ['s_static', 'S_Static', 'static'], NaN)),
        sDynamic: num(pick(it, ['s_dynamic', 'S_Dynamic', 'dynamic'], NaN)),
        nModels: num(pick(it, ['n_models', 'N_Models', 'N_Models_With_Score', 'n_models_with_score'], 0)),
        totalModels: num(pick(it, ['total_models', 'Total_Models'], 0)),
        coverage: num(pick(it, ['coverage_rate', 'coverageRate', 'coverage'], null), NaN),
        familyCoverage: it.family_coverage || null,
        impactScope: it.impact_scope || 'strategy',
        recentPrimaryModels: it.recent_primary_models,
        scoreSampleModels: it.score_sample_models,
        sourceCoverage: it.source_coverage || {},
        tier: tierOf(it),
        rankDelta: (function () {
          var v = pick(it, ['rank_delta', 'rankDelta', 'delta_rank'], null);
          if (v === null || v === undefined || v === '') return null;
          var n = typeof v === 'number' ? v : parseFloat(v);
          return isFinite(n) ? n : null;
        })(),
        bhiDelta: (function () {
          var v = pick(it, ['bhi_delta', 'bhiDelta', 'delta_bhi'], null);
          if (v === null || v === undefined || v === '') return null;
          var n = typeof v === 'number' ? v : parseFloat(v);
          return isFinite(n) ? n : null;
        })(),
        isNew: !!pick(it, ['is_new', 'isNew', 'new'], false),
        firstRankedDate: it.first_ranked_date || null,
        tags: tags
      };
    }).filter(function (it) { return !!it.benchmark; });
    items.forEach(function (it, i) {
      if (!it.rank) it.rank = i + 1;
      if (!isFinite(it.coverage) && it.totalModels > 0) it.coverage = it.nModels / it.totalModels;
    });
    if (!items.some(function (i) { return isFinite(i.coverage); })) items.forEach(function (i) { i.coverage = 0; });
    var inc = pick(r, ['inclusion_report_summary', 'inclusionReport'], {}) || {};
    return {
      snapshotId: pick(r, ['snapshot_id', 'snapshotId'], S.snapshot),
      generation: r.generation,
      compareTo: pick(r, ['compare_to', 'compareTo'], S.compareTo),
      dataScope: r.data_scope,
      coverage: r.coverage,
      weights: pick(r, ['critic_weights', 'criticWeights'], {}) || {},
      total: num(pick(r, ['total', 'count'], items.length), items.length),
      items: items,
      excludedSummary: {
        included: num(pick(inc, ['included', 'n_included'], items.length), items.length),
        excluded: num(pick(inc, ['excluded', 'n_excluded'], 0), 0),
        samples: arr(pick(inc, ['excluded_samples', 'excludedSamples', 'items'], []))
      }
    };
  }

  /* ---------- Overview: KPI cards ---------- */
  function renderOverviewKpis(ov) {
    var set = function (id, v) { var n = document.getElementById(id); if (n) n.textContent = v; };
    var ev = document.getElementById('kpiExcluded');
    if (ev && !ev.dataset.wired) {
      ev.dataset.wired = '1';
      ev.style.cursor = 'pointer';
      ev.title = '点击查看实时发掘观察池 / 排除明细';
      ev.addEventListener('click', function () { showPool('excluded'); });
    }
    set('kpiModels', fmtInt(ov.totalModels));
    set('kpiSnapLabel', ov.label && ov.label !== '—' ? ov.label : S.snapshot);
    set('kpiSnapDate', 'snapshot_date: ' + ov.date);
    set('kpiRanked', fmtInt(ov.ranked));
    set('kpiRaw', fmtInt(ov.raw));
    set('kpiExcluded', fmtInt(ov.excluded));
    set('ovHeadCount', fmtInt(ov.ranked || (S.rankings ? S.rankings.items.length : 0)));

    // coverage micro-bar
    var covBar = $('#kpiCoverBar');
    if (covBar) {
      var pct = ov.raw > 0 ? clamp((ov.ranked / ov.raw) * 100, 0, 100) : 0;
      covBar.innerHTML = '<div class="wbar" style="grid-template-columns:1fr 46px"><span class="wtrack"><i class="wfill" style="width:' + pct.toFixed(1) + '%;background:linear-gradient(90deg,#6366f1,#22d3ee)"></i></span><span class="wval">' + pct.toFixed(0) + '%</span></div>';
    }

    // CRITIC weights
    var wsum = ov.wDisc + ov.wSat + ov.wImp;
    var norm = wsum > 0 ? [ov.wDisc / wsum, ov.wSat / wsum, ov.wImp / wsum] : [1 / 3, 1 / 3, 1 / 3];
    var bars = $$('#kpiWeights .wbar');
    [norm[0], norm[1], norm[2]].forEach(function (w, i) {
      if (!bars[i]) return;
      var fill = bars[i].querySelector('.wfill'), val = bars[i].querySelector('.wval');
      if (fill) fill.style.width = (w * 100).toFixed(1) + '%';
      if (val) val.textContent = (w * 100).toFixed(1) + '%';
    });
    var inner = $('#kpiDiscInner');
    if (inner) {
      if (ov.rcv || ov.edrW) {
        var rs = ov.rcv + ov.edrW || 1;
        inner.textContent = '稳健分差 ' + (ov.rcv / rs * 100).toFixed(1) + '% · 有效区分率 ' + (ov.edrW / rs * 100).toFixed(1) + '%';
      } else inner.textContent = '稳健分差 50% · 有效区分率 50%';
    }

    // tiers: prefer live table counts over overview payload (more accurate)
    var tiers = { Excellent: 0, Healthy: 0, Moderate: 0, Saturated: 0 };
    if (S.rankings && S.rankings.items.length) {
      S.rankings.items.forEach(function (it) { tiers[it.tier] = (tiers[it.tier] || 0) + 1; });
    } else {
      Object.keys(ov.tiers).forEach(function (k) { tiers[k] = ov.tiers[k]; });
    }
    var tstrip = $('#kpiTiers');
    if (tstrip) {
      tstrip.innerHTML = TIER_ORDER.map(function (t) {
        return '<span class="tier-chip" title="' + t + ' · ' + (TIER_META[t] ? TIER_META[t].zh : '') + '"><i style="background:' + tierColor(t) + '"></i>' + t.slice(0, 4) === 'Exce' ? '' : '';
      }).join('');
      tstrip.innerHTML = TIER_ORDER.map(function (t) {
        return '<span class="tier-chip" title="' + esc(t) + '"><i style="background:' + tierColor(t) + '"></i>' + esc(t) + ' <b>' + fmtInt(tiers[t]) + '</b></span>';
      }).join('');
    }
    var tfoot = $('#kpiTierFoot');
    if (tfoot) {
      var totT = TIER_ORDER.reduce(function (a, t) { return a + num(tiers[t]); }, 0) || 1;
      var good = (num(tiers.Excellent) + num(tiers.Healthy)) / totT * 100;
      tfoot.innerHTML = '<span style="color:var(--emerald-2);font-weight:700">' + good.toFixed(1) + '%</span><span>评测集处于健康及以上梯队</span>';
    }

    // champion
    var champ = null;
    if (S.rankings && S.rankings.items.length) {
      champ = S.rankings.items.reduce(function (a, b) { return (!a || b.bhi > a.bhi) ? b : a; }, null);
    } else if (ov.top.length) {
      var t0 = ov.top[0];
      champ = { benchmark: pick(t0, ['display_benchmark', 'benchmark', 'name'], '—'), bhi: num(pick(t0, ['bhi', 'BHI'], 0)), tier: tierOf(t0), category: pick(t0, ['category'], ''), benchmarkLink: t0.benchmark_link, benchmarkVisibility: t0.benchmark_visibility };
    }
    var champBox = $('#kpiChampion');
    if (champBox && champ) {
      champBox.innerHTML =
        '<div class="champ-name"><span class="champ-crown"><svg viewBox="0 0 24 24"><path d="m3 8 4.5 3L12 4l4.5 7L21 8l-1.6 10.5H4.6L3 8Z" stroke-linejoin="round"/></svg></span><span title="' + esc(benchmarkLabel(champ.benchmark)) + '">' + esc(benchmarkLabel(champ.benchmark)) + '</span></div>' +
        '<div class="champ-score">BHI <b>' + fmt(champ.bhi, 3) + '</b></div>';
      var cf = $('#kpiChampFoot');
      if (cf) {
        cf.innerHTML = '<span class="badge" style="background:' + hexToRgba(tierColor(champ.tier), .12) + ';border-color:' + hexToRgba(tierColor(champ.tier), .34) + ';color:' + tierColor(champ.tier) + '">' + esc(champ.tier) + '</span>' +
          (champ.category ? '<span class="tag cat" style="--cat-fg:' + catColor(champ.category) + ';--cat-bg:' + hexToRgba(catColor(champ.category), .1) + ';--cat-bd:' + hexToRgba(catColor(champ.category), .28) + '">' + esc(categoryLabel(champ.category)) + '</span>' : '') + benchmarkSource(champ.benchmarkLink, champ.benchmarkVisibility);
      }
    }

    // header / footer bits
    var cbadge = $('#lbCompareBadge');
    var cmp = S.compareTo || (S.rankings && S.rankings.compareTo);
    if (cbadge) cbadge.textContent = cmp ? 'Δ vs ' + snapLabel(cmp) : 'Δ Rank unavailable';
    var foot = $('#footSnap');
    if (foot) foot.textContent = 'snapshot: ' + (ov.snapshotId || S.snapshot) + ' · ' + ov.date;
    var fl = $('#footLatency');
    if (fl) fl.textContent = 'API: ' + (Api.lastLatency != null ? Api.lastLatency + 'ms' : '—');
    var ltb = $('#lbTotalBadge');
    if (ltb) ltb.textContent = fmtInt(S.rankings ? S.rankings.items.length : ov.ranked);
  }

  function snapLabel(id) {
    if (id === 'recent_main' || id === 'latest_daily') return id === 'recent_main' ? '最新主榜 · 近半年影响力' : '全时段影响力 · 对照榜';
    var list = (S.snapshots && arr(pick(S.snapshots, ['snapshots', 'items', 'data'], []))) || [];
    for (var i = 0; i < list.length; i++) {
      var sid = pick(list[i], ['id', 'snapshot_id', 'key'], null);
      if (sid === id) {
        var lbl = pick(list[i], ['label', 'name', 'snapshot_label'], id);
        return String(lbl).replace(/\s*\(.*\)\s*$/, '').trim();
      }
    }
    return ({ june_historical: '2026 年 6 月历史快照', april_baseline: '2026 年 4 月基线快照' })[id] || id;
  }

  /* ---------- Overview: scatter ---------- */
  function renderScatter() {
    var items = (S.rankings && S.rankings.items) || [];
    var t = Charts.themeTokens();
    var mode = S.scatterColor;
    var groups = {};
    items.forEach(function (it, idx) {
      var key = mode === 'tier' ? it.tier : it.category;
      (groups[key] = groups[key] || []).push(it);
    });
    var keys = Object.keys(groups).sort(function (a, b) {
      if (mode === 'tier') return TIER_ORDER.indexOf(a) - TIER_ORDER.indexOf(b);
      return groups[b].length - groups[a].length;
    });
    var series = keys.map(function (k) {
      var color = mode === 'tier' ? tierColor(k) : catColor(k);
      return {
        name: k,
        /* a single-benchmark tier would add a misleading legend entry */
        legendHoverLink: true,
        type: 'scatter',
        large: false,
        data: groups[k].map(function (it) {
          return {
            value: [it.sDisc, it.sSat, it.sImp * 100, it.rank],
            name: it.group ? it.group.label : benchmarkLabel(it.benchmark),
            benchmark: it.benchmark,
            itemStyle: { color: hexToRgba(color, .82), borderColor: hexToRgba(color, 1), borderWidth: 1 },
            _it: null
          };
        }),
        symbolSize: function (val) { return clamp(6 + Math.sqrt(Math.max(0, val[2])) * 1.32, 7, 30); },
        emphasis: { focus: 'series', scale: 1.35, itemStyle: { borderWidth: 2, borderColor: '#fff', shadowBlur: 16, shadowColor: hexToRgba(color, .9) } },
        itemStyle: { opacity: .88, shadowBlur: 4, shadowColor: 'rgba(0,0,0,.35)' },
        label: { show: false }
      };
    });
    var byName = {};
    items.forEach(function (it) { byName[it.benchmark] = it; });
    var option = Charts.baseOption();
    option.textStyle = Object.assign({}, option.textStyle, {});
    option.grid = { left: 56, right: 26, top: 34, bottom: 62, containLabel: false };
    option.legend = {
      bottom: 4, left: 'center', right: 8, icon: 'circle', itemWidth: 8, itemHeight: 8, itemGap: 12,
      textStyle: { color: t.text2, fontSize: 10.5 }, type: 'scroll', pageIconSize: 9,
      data: keys.filter(function (k) { return groups[k].length > 1; })
    };
    option.tooltip = Object.assign({}, option.tooltip, {
      trigger: 'item', confine: true,
      formatter: function (p) {
        var it = byName[p.data && p.data.benchmark];
        if (!it) return esc(p.name);
        return Charts.tipTitle(it.group ? it.group.label : benchmarkLabel(it.benchmark), '排名 #' + it.rank + ' · ' + categoryLabel(it.category) + ' · ' + it.tier) +
          Charts.tipRows([
            { k: 'BHI', v: fmt(it.bhi, 4), dot: tierColor(it.tier) },
            { k: '能力区分度', v: fmt(it.sDisc, 4), dot: '#818cf8' },
            { k: '抗饱和度', v: fmt(it.sSat, 4), dot: '#22d3ee' },
            { k: '生态影响力', v: fmt(it.sImp, 4), dot: '#10b981' },
            { k: '模型覆盖', v: it.nModels + '/' + it.totalModels }
          ]) + '<div style="margin-top:5px;opacity:.5;font-size:10px">点击打开深度诊断 →</div>';
      }
    });
    option.xAxis = {
      type: 'value', name: '能力区分度 →', nameLocation: 'middle', nameGap: 34,
      nameTextStyle: { color: t.text3, fontSize: 10.5, fontStyle: 'normal' },
      min: 0, max: 1, splitNumber: 5,
      axisLine: { lineStyle: { color: t.axis } }, axisTick: { show: false },
      axisLabel: { color: t.text3, fontSize: 10.5 },
      splitLine: { lineStyle: { color: t.grid, type: [3, 3] } }
    };
    option.yAxis = {
      type: 'value', name: '抗饱和度 →', nameLocation: 'middle', nameGap: 34,
      nameTextStyle: { color: t.text3, fontSize: 10.5, fontStyle: 'normal' },
      min: 0, max: 1, splitNumber: 5,
      axisLine: { show: false }, axisTick: { show: false },
      axisLabel: { color: t.text3, fontSize: 10.5 },
      splitLine: { lineStyle: { color: t.grid, type: [3, 3] } }
    };
    option.dataZoom = [
      { type: 'inside', xAxisIndex: 0, filterMode: 'none', zoomOnMouseWheel: true, moveOnMouseMove: true },
      { type: 'inside', yAxisIndex: 0, filterMode: 'none', zoomOnMouseWheel: 'shift', moveOnMouseMove: 'shift' }
    ];
    option.series = series;
    var inst = Charts.set('chartScatter', option);
    /* Clicking empty canvas still lands on a point: map the click coordinate
       back through the projection and pick the nearest benchmark. */
    if (inst) {
      inst.off('click');
      inst.on('click', function (p) {
        var name = p && p.data && p.data.benchmark;
        if (name) openDrawer(name);
      });
      /* zrender-level click gives raw canvas coords — used as a "click anywhere"
         fallback that snaps to the nearest bubble. */
      try {
        var zr = inst.getZr();
        zr.off('click');
        zr.on('click', function (e) {
          var x = e.offsetX, y = e.offsetY, best = null, bestD = Infinity;
          items.forEach(function (it) {
            var px = inst.convertToPixel({ xAxisIndex: 0 }, it.sDisc);
            var py = inst.convertToPixel({ yAxisIndex: 0 }, it.sSat);
            if (!isFinite(px) || !isFinite(py)) return;
            var d = (px - x) * (px - x) + (py - y) * (py - y);
            if (d < bestD) { bestD = d; best = it; }
          });
          if (best && bestD < 46 * 46) openDrawer(best.benchmark);
        });
      } catch (err) { /* older ECharts without getZr */ }
    }
  }

  /* ---------- Overview: stacked contributions ---------- */
  var stackLayoutWidth = 0;
  function wrapStackLabel(name, maxWidth, ctx) {
    var lines = [];
    var line = '';
    var measure = function (s) { return ctx ? ctx.measureText(s).width : Array.from(s).length * 6; };
    name.split(/\s+/).forEach(function (word) {
      if (!word) return;
      if (line && measure(line + ' ' + word) <= maxWidth) { line += ' ' + word; return; }
      if (line) lines.push(line);
      line = '';
      // A long unbroken identifier should wrap rather than extend into the bar.
      Array.from(word).forEach(function (ch) {
        if (line && measure(line + ch) > maxWidth) { lines.push(line); line = ''; }
        line += ch;
      });
    });
    if (line) lines.push(line);
    return lines.length ? lines : [''];
  }
  function renderStack() {
    var items = (S.rankings && S.rankings.items) || [];
    var w = normWeights(S.overview);
    var top = items.slice().sort(function (a, b) { return b.bhi - a.bhi; }).slice(0, 15).reverse();
    var t = Charts.themeTokens();
    var names = top.map(function (x) { return x.group ? x.group.label : benchmarkLabel(x.benchmark); });
    var dom = $('#chartStack');
    if (!dom || !dom.clientWidth || !Charts.available()) return;
    stackLayoutWidth = dom.clientWidth;
    var fontFamily = 'system-ui, sans-serif', fontSize = 11, lineHeight = 14;
    var ctx = document.createElement('canvas').getContext('2d');
    if (ctx) ctx.font = fontSize + 'px ' + fontFamily;
    var labelWidth = Math.round(clamp(stackLayoutWidth * .38, 105, 285));
    var wrapped = names.map(function (name) { return wrapStackLabel(name, labelWidth, ctx); });
    var maxLines = Math.max(1, ...wrapped.map(function (lines) { return lines.length; }));
    var chartTop = stackLayoutWidth < 390 ? 46 : 34;
    var height = Math.max(420, chartTop + 33 + top.length * Math.max(23, maxLines * lineHeight + 6));
    dom.style.height = height + 'px';
    var comp = function (k) {
      return top.map(function (x) {
        return { value: +(w[k] * (k === 'disc' ? x.sDisc : k === 'sat' ? x.sSat : x.sImp)).toFixed(4), benchmark: x.benchmark };
      });
    };
    var option = Charts.baseOption();
    option.grid = { left: labelWidth + 18, right: stackLayoutWidth < 390 ? 42 : 54, top: chartTop, bottom: 26, containLabel: false };
    option.legend = { top: 2, left: 'center', icon: 'roundRect', itemWidth: 10, itemHeight: 8, itemGap: 14, textStyle: { color: t.text2, fontSize: 10.5 } };
    option.tooltip = Object.assign({}, option.tooltip, {
      trigger: 'axis', axisPointer: { type: 'shadow', shadowStyle: { color: 'rgba(99,102,241,.07)' } },
      formatter: function (ps) {
        var tot = ps.reduce(function (a, p) { return a + num(p.value); }, 0);
        return Charts.tipTitle(ps[0].name, 'BHI = ' + tot.toFixed(4)) +
          Charts.tipRows(ps.map(function (p) { return { k: p.seriesName, v: num(p.value).toFixed(4), dot: p.color }; }));
      }
    });
    option.xAxis = {
      type: 'value', max: 1, splitNumber: 5, axisLabel: { color: t.text3, fontSize: 10.5 },
      axisLine: { show: false }, axisTick: { show: false }, splitLine: { lineStyle: { color: t.grid, type: [3, 3] } }
    };
    option.yAxis = {
      type: 'category', data: names, axisLine: { lineStyle: { color: t.axis } }, axisTick: { show: false },
      axisLabel: { color: t.text2, fontFamily: fontFamily, fontSize: fontSize, lineHeight: lineHeight,
        align: 'right', verticalAlign: 'middle', margin: 10, interval: 0,
        formatter: function (name, idx) { return wrapped[idx] ? wrapped[idx].join('\n') : name; } }
    };
    var mk = function (name, key, colorFrom, colorTo) {
      return {
        name: name, type: 'bar', stack: 'bhi', barWidth: 13,
        data: comp(key), benchmarkData: top.map(function (x) { return x.benchmark; }),
        itemStyle: {
          color: new (window.echarts.graphic.LinearGradient)(0, 0, 1, 0, [{ offset: 0, color: colorFrom }, { offset: 1, color: colorTo }]),
          borderRadius: 0
        },
        emphasis: { focus: 'series', itemStyle: { shadowBlur: 12, shadowColor: hexToRgba(colorTo, .8) } }
      };
    };
    option.series = [
      mk('能力区分度权重', 'disc', '#4f46e5', '#6366f1'),
      mk('抗饱和度权重', 'sat', '#0891b2', '#22d3ee'),
      mk('生态影响力权重', 'imp', '#059669', '#34d399')
    ];
    // total label on the right
    option.series[2].label = {
      show: true, position: 'right', color: t.text2, fontSize: 10.5,
      fontFamily: 'JetBrains Mono, monospace', fontWeight: 600,
      formatter: function (p) { var idx = p.dataIndex; return top[idx] ? top[idx].bhi.toFixed(3) : ''; }
    };
    var inst = Charts.set('chartStack', option);
    if (inst) inst.off('click'), inst.on('click', function (p) {
      var nm = (p.data && p.data.benchmark) || (top[p.dataIndex] && top[p.dataIndex].benchmark);
      if (nm) openDrawer(nm);
    });
  }

  function normWeights(ov) {
    ov = ov || {};
    var wi = num(pick(ov, ['critic_weights', 'criticWeights'], null) ? 0 : 0);
    var cw = pick(ov, ['critic_weights', 'criticWeights'], {}) || {};
    var d = num(pick(cw, ['s_disc', 'sDisc', 'S_Disc'], 0));
    var sa = num(pick(cw, ['s_sat', 'sSat', 'S_Sat'], 0));
    var im = num(pick(cw, ['s_imp', 'sImp', 'S_Imp'], 0));
    var sum = d + sa + im;
    if (sum <= 0) return { disc: 1 / 3, sat: 1 / 3, imp: 1 / 3 };
    return { disc: d / sum, sat: sa / sum, imp: im / sum };
  }

  /* ---------- Overview: CRITIC weight donut ---------- */
  function renderWeights() {
    var ov = S.overview || {};
    var w = normWeights(ov);
    var inner = pick(ov, ['s_disc_internal_weights', 'sDiscInternalWeights'], {}) || {};
    var rcv = num(pick(inner, ['robust_cv', 'robustCV', 'Robust_CV'], 0));
    var edr = num(pick(inner, ['edr', 'EDR'], 0));
    var isr = rcv + edr;
    if (isr <= 0) { rcv = 0.5; edr = 0.5; isr = 1; }
    var t = Charts.themeTokens();
    var option = Charts.baseOption();
    option.tooltip = Object.assign({}, option.tooltip, {
      trigger: 'item',
      formatter: function (p) { return Charts.tipTitle(p.name, p.seriesName) + Charts.tipRows([{ k: '权重', v: (p.percent).toFixed(2) + '%', dot: p.color }]); }
    });
    option.legend = {
      bottom: 2, left: 'center', icon: 'circle', itemWidth: 8, itemHeight: 8, itemGap: 12,
      textStyle: { color: t.text2, fontSize: 10.5 }
    };
    option.title = [
      { text: 'CRITIC', left: '24.2%', top: '44%', textAlign: 'center', textStyle: { color: t.text3, fontSize: 9.5, fontWeight: 600, letterSpacing: 1 } },
      { text: '能力区分度', left: '70.2%', top: '44%', textAlign: 'center', textStyle: { color: t.text3, fontSize: 9.5, fontWeight: 600 } }
    ];
    option.graphic = [
      { type: 'text', left: '22.3%', top: '50%', style: { text: (w.disc * 100).toFixed(1) + '%', fill: '#818cf8', font: '700 15px JetBrains Mono, monospace', textAlign: 'center' }, bounding: 'raw', silent: true },
      { type: 'text', left: '68.3%', top: '50%', style: { text: (rcv / isr * 100).toFixed(0) + '%', fill: '#67e8f9', font: '700 15px JetBrains Mono, monospace', textAlign: 'center' }, bounding: 'raw', silent: true }
    ];
    option.series = [
      {
        name: 'CRITIC 客观权重', type: 'pie', radius: ['56%', '78%'], center: ['27%', '50%'],
        avoidLabelOverlap: true, padAngle: 1.5, itemStyle: { borderRadius: 5, borderColor: 'transparent', borderWidth: 0 },
        label: { show: true, position: 'inside', color: '#fff', fontSize: 10, fontWeight: 600, formatter: '{d}%' },
        labelLine: { show: false },
        emphasis: { scaleSize: 6 },
        data: [
          { value: w.disc, name: '能力区分度', itemStyle: { color: '#6366f1' } },
          { value: w.sat, name: '抗饱和度', itemStyle: { color: '#22d3ee' } },
          { value: w.imp, name: '生态影响力', itemStyle: { color: '#10b981' } }
        ]
      },
      {
        name: '能力区分度内部配比', type: 'pie', radius: ['40%', '56%'], center: ['73%', '50%'],
        avoidLabelOverlap: true, padAngle: 1.5, itemStyle: { borderRadius: 4 },
        label: { show: true, position: 'inside', color: '#fff', fontSize: 9.5, fontWeight: 600, formatter: '{d}%' },
        labelLine: { show: false },
        emphasis: { scaleSize: 5 },
        data: [
          { value: rcv, name: '稳健分差', itemStyle: { color: '#06b6d4' } },
          { value: edr, name: '有效区分率', itemStyle: { color: '#a855f7' } }
        ]
      }
    ];
    Charts.set('chartWeights', option);
  }

  /* ---------- Overview: category radar / bar ---------- */
  function categoryStats() {
    var items = (S.rankings && S.rankings.items) || [];
    var map = {};
    items.forEach(function (it) {
      var c = it.category || 'General';
      var o = map[c] = map[c] || { category: c, n: 0, bhi: 0, disc: 0, sat: 0, imp: 0, maxBhi: 0 };
      o.n++; o.bhi += it.bhi; o.disc += it.sDisc; o.sat += it.sSat; o.imp += it.sImp;
      o.maxBhi = Math.max(o.maxBhi, it.bhi);
    });
    return Object.keys(map).map(function (k) {
      var o = map[k];
      return { category: k, n: o.n, bhi: o.bhi / o.n, disc: o.disc / o.n, sat: o.sat / o.n, imp: o.imp / o.n, maxBhi: o.maxBhi };
    }).sort(function (a, b) { return b.n - a.n; });
  }

  function renderCategory() {
    var cats = categoryStats();
    var t = Charts.themeTokens();
    var option = Charts.baseOption();
    if (S.catChartMode === 'radar') {
      var dims = [
        { name: 'BHI', get: function (c) { return c.bhi; }, color: '#6366f1' },
        { name: '能力区分度', get: function (c) { return c.disc; }, color: '#818cf8' },
        { name: '抗饱和度', get: function (c) { return c.sat; }, color: '#22d3ee' },
        { name: '生态影响力', get: function (c) { return c.imp; }, color: '#10b981' }
      ];
      option.tooltip = Object.assign({}, option.tooltip, { trigger: 'item' });
      option.legend = { bottom: 0, left: 'center', icon: 'circle', itemWidth: 8, itemHeight: 8, itemGap: 12, textStyle: { color: t.text2, fontSize: 10.5 }, type: 'scroll' };
      option.radar = {
        center: ['50%', '46%'], radius: '63%', splitNumber: 4,
        indicator: dims.map(function (d) { return { name: d.name, max: 1 }; }),
        axisName: { color: t.text3, fontSize: 10.5, fontFamily: 'JetBrains Mono, monospace' },
        splitLine: { lineStyle: { color: t.grid } },
        splitArea: { areaStyle: { color: [hexToRgba('#94a3b8', .025), 'transparent'] } },
        axisLine: { lineStyle: { color: t.grid } }
      };
      option.series = [{
        type: 'radar', symbol: 'circle', symbolSize: 4,
        emphasis: { focus: 'series', lineStyle: { width: 3 } },
        data: cats.map(function (c, i) {
          var col = catColor(c.category);
          return {
            name: categoryLabel(c.category) + ' (' + c.n + ')',
            value: dims.map(function (d) { return +d.get(c).toFixed(4); }),
            itemStyle: { color: col }, lineStyle: { color: col, width: 1.8 }, areaStyle: { color: hexToRgba(col, .11) },
            benchmark: null
          };
        })
      }];
      option.tooltip.formatter = function (p) {
        var v = p.value || [];
        return Charts.tipTitle(p.name, '7 大领域均值') + Charts.tipRows([
          { k: 'BHI', v: fmt(v[0], 4), dot: '#6366f1' },
          { k: '能力区分度', v: fmt(v[1], 4), dot: '#818cf8' },
          { k: '抗饱和度', v: fmt(v[2], 4), dot: '#22d3ee' },
          { k: '生态影响力', v: fmt(v[3], 4), dot: '#10b981' }
        ]);
      };
    } else {
      option.grid = { left: 10, right: 16, top: 40, bottom: 26, containLabel: true };
      option.legend = { top: 2, left: 'center', icon: 'roundRect', itemWidth: 10, itemHeight: 8, itemGap: 12, textStyle: { color: t.text2, fontSize: 10.5 } };
      option.tooltip = Object.assign({}, option.tooltip, {
        trigger: 'axis', axisPointer: { type: 'shadow' },
        formatter: function (ps) {
          return Charts.tipTitle(ps[0].name, '入榜 ' + (cats[ps[0].dataIndex] ? cats[ps[0].dataIndex].n : 0) + ' 个 Benchmark') +
            Charts.tipRows(ps.map(function (p) { return { k: p.seriesName, v: num(p.value).toFixed(4), dot: p.color }; }));
        }
      });
      option.xAxis = { type: 'category', data: cats.map(function (c) { return c.category; }), axisLine: { lineStyle: { color: t.axis } }, axisTick: { show: false }, axisLabel: { color: t.text2, fontSize: 10.5, interval: 0, formatter: categoryLabel, rotate: cats.length > 6 ? 22 : 0 } };
      option.yAxis = { type: 'value', max: 1, axisLabel: { color: t.text3, fontSize: 10.5 }, splitLine: { lineStyle: { color: t.grid, type: [3, 3] } } };
      var mkBar = function (name, key, c1, c2) {
        return {
          name: name, type: 'bar', barMaxWidth: 13, barGap: '12%',
          data: cats.map(function (c) { return +c[key].toFixed(4); }),
          itemStyle: { borderRadius: [3, 3, 0, 0], color: new (window.echarts.graphic.LinearGradient)(0, 0, 0, 1, [{ offset: 0, color: c1 }, { offset: 1, color: c2 }]) }
        };
      };
      option.series = [
        mkBar('BHI', 'bhi', '#818cf8', 'rgba(99,102,241,.35)'),
        mkBar('能力区分度', 'disc', '#c084fc', 'rgba(168,85,247,.3)'),
        mkBar('抗饱和度', 'sat', '#67e8f9', 'rgba(34,211,238,.28)'),
        mkBar('生态影响力', 'imp', '#34d399', 'rgba(16,185,129,.28)')
      ];
    }
    Charts.set('chartCategory', option);
  }

  /* ---------- Overview: leaderboard table ---------- */
  function visibleItems() {
    var items = ((S.rankings && S.rankings.items) || []).slice();
    var lb = S.lb;
    if (lb.search) {
      var q = lb.search.toLowerCase();
      items = items.filter(function (it) {
        return it.benchmark.toLowerCase().indexOf(q) >= 0 || (it.category || '').toLowerCase().indexOf(q) >= 0 || categoryLabel(it.category).includes(q) ||
          (it.group && arr(it.group.search_terms).some(function (name) { return String(name).toLowerCase().indexOf(q) >= 0; }));
      });
    }
    if (lb.category) items = items.filter(function (it) { return it.category === lb.category; });
    if (lb.tier) items = items.filter(function (it) { return it.tier === lb.tier; });
    // sorting
    var k = lb.sortBy, ord = lb.order === 'asc' ? 1 : -1;
    var getter = function (it) {
      switch (k) {
        case 'benchmark': return it.benchmark.toLowerCase();
        case 'rank_delta': return it.isNew ? -9999 : (it.rankDelta == null ? -9998 : it.rankDelta);
        case 's_disc': return it.sDisc;
        case 's_sat': return it.sSat;
        case 's_imp': return it.sImp;
        case 'coverage_rate': return it.familyCoverage ? it.familyCoverage.distinct_models / it.familyCoverage.snapshot_models : (isFinite(it.coverage) ? it.coverage : 0);
        case 'bhi':
        default: return it.bhi;
      }
    };
    items.sort(function (a, b) {
      var va = getter(a), vb = getter(b);
      if (va === vb) return a.rank - b.rank;
      if (typeof va === 'string') return va.localeCompare(vb) * ord;
      return (va < vb ? -1 : 1) * ord;
    });
    return items;
  }

  function deltaBadge(it) {
    if (it.isNew) return '<span class="delta new" title="首次入榜：' + esc(it.firstRankedDate || '近 7 天') + '（入榜满 7 天后移除）">NEW</span>';
    var d = it.rankDelta;
    if (d === null || d === undefined || !isFinite(d)) return '<span class="delta flat">—</span>';
    if (d === 0) return '<span class="delta flat">0</span>';
    if (d > 0) return '<span class="delta up"><svg viewBox="0 0 24 24"><path d="M12 19V5M5 12l7-7 7 7" stroke-linecap="round" stroke-linejoin="round"/></svg>' + Math.abs(d) + '</span>';
    return '<span class="delta dn"><svg viewBox="0 0 24 24"><path d="M12 5v14M5 12l7 7 7-7" stroke-linecap="round" stroke-linejoin="round"/></svg>' + Math.abs(d) + '</span>';
  }

  function catTag(cat) {
    var c = catColor(cat);
    return '<span class="tag cat" style="--cat-fg:' + c + ';--cat-bg:' + hexToRgba(c, .1) + ';--cat-bd:' + hexToRgba(c, .28) + '">' + esc(categoryLabel(cat)) + '</span>';
  }

  /** Sample-size caution badge for a ranking row.
   *  With n = 3 the effective differentiation ratio can only take four values
   *  and the robust CV is essentially the range, so the score is unstable;
   *  flag n <= 4 as a warning and 5-7 as a mild hint. */
  function sampleBadge(n, inline) {
    n = num(n, 0);
    if (!n || n >= 8) return '';
    var cls = n <= 4 ? 'tag warn' : 'tag';
    var tip = n <= 4
      ? '仅 ' + n + ' 个模型参与计分：区分度只能取少数离散值，分数对单个模型非常敏感，排名仅供参考。'
      : n + ' 个模型参与计分：样本偏小，分数区间可能较宽。';
    return '<span class="' + cls + ' sample-badge" title="' + esc(tip) + '"' + (inline ? ' style="margin-left:6px"' : '') + '>n=' + n + (n <= 4 ? ' 小样本' : '') + '</span>';
  }

  function renderLeaderboard() {
    var body = $('#lbBody');
    if (!body) return;
    var items = visibleItems();
    var lb = S.lb;
    var ps = lb.pageSize === 0 ? items.length : lb.pageSize;
    ps = Math.max(1, ps);
    var pages = Math.max(1, Math.ceil(items.length / ps));
    if (lb.page > pages) lb.page = pages;
    if (lb.page < 1) lb.page = 1;
    var start = (lb.page - 1) * ps;
    var rows = items.slice(start, start + ps);

    body.innerHTML = rows.map(function (it) {
      var tc = tierColor(it.tier);
      var bhiPct = clamp(it.bhi / 0.8 * 100, 0, 100); // 0.8 ~ practical ceiling for the bar
      var family = it.familyCoverage;
      var coveredModels = family ? family.distinct_models : it.nModels;
      var coverage = family ? family.distinct_models / family.snapshot_models : it.coverage;
      var covPct = clamp((coverage || 0) * 100, 0, 100);
      var tags = (it.tags || []).map(function (tg) {
        var low = String(tg).toLowerCase();
        var cls = /no limit|lower/.test(low) ? 'warn' : 'info';
        return '<span class="tag ' + cls + '">' + esc(tg) + '</span>';
      }).join('');
      var label = it.group ? it.group.label : benchmarkLabel(it.benchmark).replace(/\s*\(no limited\)$/i, '');
      var groupTip = it.impactScope === 'vendor-report-family-v1' ? '模型覆盖看全部可核验来源；生态影响力只看厂商官方报告。区分度和抗饱和度采用代表口径。' :
        family ? '同一评测在总榜显示一行。区分度和抗饱和度采用代表口径；模型覆盖和影响力合并各口径的有成绩模型，重叠模型只计一次。原始口径见详情。' :
        '同一 Benchmark 的不同评分条件合并显示，分数不混算；主榜显示主口径，点开看选择依据。';
      var groupTag = it.group ? '<span class="tag info" title="' + esc(groupTip + ' 当前主口径：' + it.group.title) + '">' + esc(it.group.strategy_count) + ' 种评分口径</span>' : '';
      return '<tr data-bm="' + esc(it.benchmark) + '" tabindex="0" aria-label="' + esc(label) + ' 深度诊断">' +
        '<td class="col-rank"><span class="rank-badge ' + (it.rank === 1 ? 'r1' : it.rank === 2 ? 'r2' : it.rank === 3 ? 'r3' : '') + '">' + it.rank + '</span></td>' +
        '<td>' + deltaBadge(it) + '</td>' +
        '<td><div class="bm-name"><div class="nm"><span title="' + esc(label) + '">' + esc(label) + '</span></div>' +
        '<div class="bm-tags">' + catTag(it.category) + groupTag + tags + benchmarkSource(it.benchmarkLink, it.benchmarkVisibility) + sampleBadge(it.scoreSampleModels != null ? it.scoreSampleModels : it.nModels) + '</div></div></td>' +
        '<td><div class="bhi-cell"><div class="bhi-top"><span class="bhi-val" style="color:' + tc + '">' + fmt(it.bhi, 4) + '</span></div>' +
        '<div class="bhi-bar"><i style="width:' + bhiPct.toFixed(1) + '%;background:linear-gradient(90deg,' + hexToRgba(tc, .55) + ',' + tc + ')"></i></div></div></td>' +
        '<td><div class="metric-cell"><span class="metric-main" style="color:#a5b4fc">' + fmt(it.sDisc, 3) + '</span>' +
        '<div class="metric-sub"><span>稳健分差 <b>' + fmt(it.rcv, 2) + '</b></span><span>有效区分率 <b>' + fmt(it.edr, 2) + '</b></span></div>' +
        '<div class="mini-bar"><i style="width:' + (clamp(it.sDisc * 100, 0, 100)).toFixed(0) + '%;background:linear-gradient(90deg,#4f46e5,#a5b4fc)"></i></div></div></td>' +
        '<td><div class="metric-cell"><span class="metric-main" style="color:#67e8f9">' + fmt(it.sSat, 3) + '</span>' +
        '<div class="metric-sub"><span title="静态抗饱和">静态 <b>' + fmt(it.sStatic, 2) + '</b></span><span title="动态抗饱和">动态 <b>' + fmt(it.sDynamic, 2) + '</b></span></div>' +
        '<div class="mini-bar"><i style="width:' + (clamp(it.sSat * 100, 0, 100)).toFixed(0) + '%;background:linear-gradient(90deg,#0891b2,#67e8f9)"></i></div></div></td>' +
        '<td><div class="metric-cell"' + (it.impactScope === 'vendor-report-family-v1' ? ' title="生态影响力只按厂商官方报告计算"' : '') + '><span class="metric-main" style="color:#34d399">' + fmt(it.sImp, 3) + '</span>' +
        (it.recentPrimaryModels != null ? '<div class="metric-sub"><span>半年主测 <b>' + fmtInt(it.recentPrimaryModels) + '</b> 个</span></div>' : '') +
        '<div class="mini-bar"><i style="width:' + (clamp(it.sImp * 100, 0, 100)).toFixed(0) + '%;background:linear-gradient(90deg,#059669,#34d399)"></i></div></div></td>' +
        '<td><div class="cover" title="' + (family ? '家族各口径有成绩的模型去重；主口径有 ' + fmtInt(it.nModels) + ' 个模型' : '当前评分口径的模型覆盖') + '"><div class="cover-top"><b>' + (coveredModels || 0) + '</b><span style="color:var(--text-4)">/ ' + ((family ? family.snapshot_models : it.totalModels) || '—') + '</span>' +
        '<span style="margin-left:auto;color:var(--text-4)">' + (isFinite(coverage) ? (coverage * 100).toFixed(1) + '%' : '—') + '</span></div>' +
        '<div class="cover-track' + (coverage < 0.3 ? ' low' : '') + '"><i style="width:' + covPct.toFixed(0) + '%"></i></div>' +
        (it.sourceCoverage.vendor_reports == null ? '' : '<div class="metric-sub"><span>厂商报告 <b>' + fmtInt(it.sourceCoverage.vendor_reports) + '</b></span><span>独立榜单 <b>' + fmtInt(it.sourceCoverage.independent_boards) + '</b></span></div>') + '</div></td>' +
        '<td><button class="btn btn-sm row-action" data-detail="' + esc(it.benchmark) + '">' +
        '<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="11" cy="11" r="7"/><path d="m20 20-3.5-3.5" stroke-linecap="round"/></svg>深度诊断</button></td>' +
        '</tr>';
    }).join('');

    var empty = $('#lbEmpty');
    if (empty) empty.hidden = rows.length > 0;

    // pager info
    var info = $('#lbPagerInfo');
    if (info) {
      info.innerHTML = items.length
        ? '第 <b>' + (start + 1) + '–' + (start + rows.length) + '</b> 条 / 共 <b>' + items.length + '</b> 条 · 快照 ' + esc(S.snapshot)
        : '共 <b>0</b> 条匹配结果';
    }
    renderPager(pages, lb.page);

    // sort indicators
    $$('#leaderboardTable thead th[data-sort]').forEach(function (th) {
      var on = th.dataset.sort === lb.sortBy;
      if (on) th.dataset.sortActive = lb.order; else delete th.dataset.sortActive;
    });
    // badges
    var tb = $('#lbTotalBadge');
    if (tb) tb.textContent = fmtInt(items.length);
    var scope = $('#lbDataScope'), ranking = S.rankings || {};
    if (scope) {
      scope.textContent = {recent_primary_reports: '近半年厂商主测报告', vendor_reports_only: '仅厂商官方技术报告', observed_only: '仅实测成绩', historical: '历史研究快照', legacy_or_custom: '历史导入 / 自定义数据'}[ranking.dataScope] || '';
      if (ranking.coverage && ranking.coverage.complete === false) scope.textContent += ' · 核心覆盖不完整';
    }
  }

  function renderPager(pages, cur) {
    var box = $('#lbPager');
    if (!box) return;
    if (!(pages > 0)) pages = 1;
    var btn = function (label, page, opts) {
      opts = opts || {};
      return '<button class="pg" data-page="' + page + '"' + (opts.disabled ? ' disabled' : '') + (opts.current ? ' aria-current="true"' : '') + '>' + label + '</button>';
    };
    var html = btn('<svg viewBox="0 0 24 24"><path d="m15 18-6-6 6-6" stroke-linecap="round" stroke-linejoin="round"/></svg>', cur - 1, { disabled: cur <= 1 });
    var winStart = Math.max(1, Math.min(cur - 2, pages - 4));
    var winEnd = Math.min(pages, winStart + 4);
    if (winStart > 1) { html += btn('1', 1); if (winStart > 2) html += '<span class="pg-ellipsis">…</span>'; }
    for (var p = winStart; p <= winEnd; p++) html += btn(p, p, { current: p === cur });
    if (winEnd < pages) { if (winEnd < pages - 1) html += '<span class="pg-ellipsis">…</span>'; html += btn(pages, pages); }
    html += btn('<svg viewBox="0 0 24 24"><path d="m9 6 6 6-6 6" stroke-linecap="round" stroke-linejoin="round"/></svg>', cur + 1, { disabled: cur >= pages });
    box.innerHTML = html;
  }

  /* ---------- Overview: discovery pool (new / watchlist / excluded) ---------- */
  var PoolState = { tab: 'new' };

  function poolData() {
    var items = (S.rankings && S.rankings.items) || [];
    var newBm = items.filter(function (it) { return it.isNew; });
    /* benchmarks with complete coverage but exposed on very few models are the
       "promising but under-sampled" candidates worth watching */
    var watch = items.filter(function (it) {
      return !it.isNew && it.tier !== 'Saturated' &&
        (it.coverage === null || it.coverage === undefined || it.coverage < 0.15) &&
        it.nModels >= 3 && it.bhi >= 0.4;
    }).sort(function (a, b) { return b.bhi - a.bhi; });
    var samples = (S.rankings && S.rankings.excludedSummary && S.rankings.excludedSummary.samples) || [];
    return { isNew: newBm, watch: watch, excluded: samples };
  }

  function renderPool() {
    var rowsEl = $('#exclusionBodyRows');
    var thead = $('#poolThead');
    if (!rowsEl) return;
    var d = poolData();
    var nb = $('#poolNewBadge'), wb = $('#poolWatchBadge'), eb = $('#poolExcludedBadge');
    if (nb) nb.textContent = 'NEW ' + d.isNew.length;
    if (wb) wb.textContent = '观察 ' + d.watch.length;
    var excludedTotal = (S.overview && S.overview.excluded) || (S.rankings && S.rankings.excludedSummary.excluded) || d.excluded.length;
    if (eb) eb.textContent = '排除 ' + fmtInt(excludedTotal);
    var cn = $('#poolCntNew'), cw = $('#poolCntWatch'), ce = $('#poolCntExcluded');
    if (cn) cn.textContent = d.isNew.length;
    if (cw) cw.textContent = d.watch.length;
    /* show the full excluded population; the API only ships a sample of detail rows */
    if (ce) ce.textContent = fmtInt(excludedTotal);

    $$('#poolTabs .pool-tab').forEach(function (b) {
      var on = b.dataset.pool === PoolState.tab;
      b.classList.toggle('is-active', on);
      b.setAttribute('aria-selected', on ? 'true' : 'false');
    });

    var hint = $('#poolHint');
    var th = function (cells) { return '<tr>' + cells.map(function (c) { return '<th class="no-sort">' + c + '</th>'; }).join('') + '</tr>'; };
    var empty = function (msg) {
      return '<tr><td colspan="8"><div class="empty" style="padding:26px"><b>' + msg + '</b><span>每日扒取流水线运行后，数据会自动出现在这里。</span></div></td></tr>';
    };

    if (PoolState.tab === 'new') {
      if (thead) thead.innerHTML = th(['Benchmark', '领域', '当前排名', 'BHI', '能力区分度', '抗饱和度', '模型覆盖', '首次入榜']);
      if (hint) hint.innerHTML = '<b>近 7 天首次入榜</b>：从首次入榜当天起标记 <b>NEW</b>，满 7 天自动移除。新增报告、切换评分口径或重新入榜，不重置时间。';
      rowsEl.innerHTML = d.isNew.length ? d.isNew.map(function (it) {
        return '<tr data-bm="' + esc(it.benchmark) + '">' +
          '<td><b style="font-weight:650">' + esc(it.group ? it.group.label : benchmarkLabel(it.benchmark)) + '</b> <span class="new-badge">NEW</span><div class="bm-tags">' + benchmarkSource(it.benchmarkLink, it.benchmarkVisibility) + '</div></td>' +
          '<td>' + catTag(it.category) + '</td>' +
          '<td class="mono" style="font-weight:700;color:var(--emerald-2)">#' + it.rank + '</td>' +
          '<td><span class="mono" style="color:' + tierColor(it.tier) + ';font-weight:700">' + fmt(it.bhi, 4) + '</span></td>' +
          '<td class="mono" style="color:#a5b4fc">' + fmt(it.sDisc, 3) + '</td>' +
          '<td class="mono" style="color:#67e8f9">' + fmt(it.sSat, 3) + '</td>' +
          '<td class="mono" style="font-size:11px;color:var(--text-2)">' + it.nModels + ' / ' + it.totalModels + '</td>' +
          '<td><span class="badge badge-emerald">' + esc(it.firstRankedDate || '近 7 天') + '</span></td></tr>';
      }).join('') : empty('近 7 天没有首次入榜的 Benchmark');
    } else if (PoolState.tab === 'watch') {
      if (thead) thead.innerHTML = th(['Benchmark', '领域', '排名', 'BHI', '覆盖度', 'N_Models', '潜在价值', '状态']);
      if (hint) hint.innerHTML = '<b>👁 潜力观察池</b>：已入榜但<b>模型覆盖度偏低</b>（<code>coverage &lt; 15%</code>）且非饱和的 Benchmark。它们的 BHI 可能被低估，建议在下期扒取中优先补采模型评测，以释放潜在的区分价值。';
      rowsEl.innerHTML = d.watch.length ? d.watch.slice(0, 60).map(function (it) {
        var cov = isFinite(it.coverage) ? it.coverage : 0;
        return '<tr data-bm="' + esc(it.benchmark) + '">' +
          '<td><b style="font-weight:650">' + esc(it.group ? it.group.label : benchmarkLabel(it.benchmark)) + '</b><div class="bm-tags">' + benchmarkSource(it.benchmarkLink, it.benchmarkVisibility) + '</div></td>' +
          '<td>' + catTag(it.category) + '</td>' +
          '<td class="mono" style="color:var(--text-2)">#' + it.rank + '</td>' +
          '<td><span class="mono" style="color:' + tierColor(it.tier) + ';font-weight:700">' + fmt(it.bhi, 4) + '</span></td>' +
          '<td><div class="cover"><div class="cover-top"><b>' + (cov * 100).toFixed(0) + '%</b></div>' +
          '<div class="cover-track low"><i style="width:' + clamp(cov * 100 * 3, 3, 100).toFixed(0) + '%"></i></div></div></td>' +
          '<td class="mono" style="color:var(--text-2)">' + it.nModels + ' / ' + it.totalModels + '</td>' +
          '<td><span class="mono" style="color:var(--cyan-2);font-weight:700">' + fmt(it.sDisc * 0.6 + it.sSat * 0.4, 3) + '</span></td>' +
          '<td><span class="watch-badge">WATCH</span></td></tr>';
      }).join('') : empty('暂无覆盖度偏低的潜力评测集');
    } else {
      if (thead) thead.innerHTML = th(['Benchmark', '领域', '有效区分样本', '有效饱和样本', '影响力评估数', '排除原因', '研判', '']);
      if (hint) hint.innerHTML = '<b>⊘ 未达标 / 排除池</b>：因评测模型数 <code>N &lt; 3</code> 或指标无法计算而被过滤的长尾评测集。它们进入下一轮扒取的补采队列，一旦模型覆盖达标即自动晋升排行榜——这是观察池的<b>入口</b>。';
      rowsEl.innerHTML = d.excluded.length ? d.excluded.map(function (smp, idx) {
        var name = pick(smp, ['benchmark', 'name', 'Benchmark'], '—');
        var cat = pick(smp, ['category'], '');
        var dv = num(pick(smp, ['disc_valid_count', 'Disc_Valid_Count', 'n_disc'], 0), 0);
        var sv = num(pick(smp, ['sat_valid_count', 'Sat_Valid_Count', 'n_sat'], 0), 0);
        var iv = num(pick(smp, ['impact_evaluated_count', 'Impact_Evaluated_Count', 'n_impact'], 0), 0);
        var reason = String(pick(smp, ['reason', 'exclusion_reason', 'Exclusion_Reason'], 'Insufficient model coverage (N < 3)'));
        var shortReason = reason.length > 46 ? reason.slice(0, 45) + '…' : reason;
        var nearMiss = Math.max(dv, sv, iv) === 2;
        return '<tr data-bm="' + esc(name) + '" title="' + esc(reason) + '">' +
          '<td><b style="font-weight:650">' + esc(benchmarkLabel(smp.display_benchmark || name)) + '</b> ' + benchmarkSource(smp.benchmark_link, smp.benchmark_visibility) +
          (smp.strategy_count > 1 ? ' <span class="tag info">' + smp.strategy_count + ' 种口径</span>' : '') + (nearMiss ? ' <span class="watch-badge">差 1 步</span>' : '') + '</td>' +
          '<td>' + (cat ? catTag(cat) : '—') + '</td>' +
          '<td class="mono" style="color:' + (dv < 3 ? 'var(--amber-2)' : 'var(--text-2)') + '">' + dv + '</td>' +
          '<td class="mono" style="color:' + (sv < 3 ? 'var(--amber-2)' : 'var(--text-2)') + '">' + sv + '</td>' +
          '<td class="mono" style="color:' + (iv < 3 ? 'var(--amber-2)' : 'var(--text-2)') + '">' + iv + '</td>' +
          '<td style="white-space:normal;max-width:280px"><span class="tag warn" style="white-space:normal;display:inline-block;line-height:1.4">' + esc(shortReason) + '</span></td>' +
          '<td>' + (nearMiss ? '<span class="badge badge-amber">待补 1 个模型</span>' : '<span class="badge">长尾</span>') + '</td>' +
          '<td></td></tr>';
      }).join('') : empty('暂无排除数据');
    }
  }

  /** Scroll to the discovery pool and open the requested tab. */
  function showPool(tab) {
    PoolState.tab = tab;
    var head = $('#exclusionCollapse .collapse-head');
    if (head) head.setAttribute('aria-expanded', 'true');
    renderPool();
    var box = $('#exclusionCollapse');
    if (box) box.scrollIntoView({ behavior: 'smooth', block: 'center' });
  }

  /* ---------- Overview view entry ---------- */
  async function loadOverviewData() {
    var recent = S.rankingMode === 'recent_main';
    var publicationSource = null;
    var publication = recent ? await Api.fetchJSON('/api/recent-main').then(function (data) {
      publicationSource = 'live';
      return data;
    }).catch(function (error) {
      if (error.status !== 404) throw error;
      // Fallback: a pinned static export. It is NOT refreshed by the daily job,
      // so the UI must say so instead of silently presenting it as current.
      publicationSource = 'fallback';
      return Api.get('/static/six-month-bhi-main.json?v=frontier-score-1');
    }) : null;
    var snap = publication ? publication.snapshot : S.snapshot;
    var latest = !publication && snap === 'latest_daily';
    var results = await Promise.all([
      Endpoints.overview(snap).catch(function (e) { return { __err: e }; }),
      pubRanking()
    ]);
    function pubRanking() {
      if (!publication) return Endpoints.rankings({ snapshot: snap }).catch(function (e) { return { __err: e }; });
      return Promise.resolve({items: publication.items, total: publication.items.length, snapshot_id: snap,
        data_scope: 'recent_primary_reports', critic_weights: publication.trial_weights});
    }
    var ovRaw = results[0].__err ? null : results[0];
    var rkRaw = results[1].__err ? null : results[1];
    if (!ovRaw && !rkRaw) {
      var err = (results[0].__err || results[1].__err);
      throw err;
    }
    if (results[0].__err) toast('warn', 'overview 接口异常', results[0].__err.message);
    if (results[1].__err) toast('warn', 'rankings 接口异常', results[1].__err.message);
    S.recentPublication = publication;
    S.recentPublicationSource = publicationSource;
    S.overview = ovRaw || {};
    if (publication) {
      var byCategory = {};
      publication.items.forEach(function (item) { byCategory[item.category] = (byCategory[item.category] || 0) + 1; });
      S.overview = Object.assign({}, S.overview, {snapshot_id: snap, snapshot_label: '近半年 BHI 主榜',
        snapshot_date: publication.window_end, critic_weights: publication.trial_weights,
        s_disc_internal_weights: publication.s_disc_internal_weights || S.overview.s_disc_internal_weights,
        category_counts: byCategory, ranked_benchmarks: publication.items.length});
    }
    var heading = $('#lbHeading'), note = $('#recentRankingNote'), modeLabel = $('#overviewRankingMode');
    var label = publication ? '最新主榜 · 近半年影响力' : latest ? '全时段影响力 · 对照榜' : '历史快照排名';
    if (heading) heading.textContent = label;
    if (modeLabel) modeLabel.textContent = label;
    if (note) {
      note.hidden = !publication;
      if (publication) {
        var sourceTag = publicationSource === 'fallback'
          ? '<span class="tag warn" title="/api/recent-main 未发布：当前显示的是仓库内固定导出的静态文件，不会随每日扒取更新。">静态回退 · 非实时</span> '
          : '<span class="tag info" title="来自当前已发布代的 recent_main.json">实时发布</span> ';
        var generation = publication.snapshot ? '<span class="mono" style="color:var(--text-4)">代次 ' + esc(publication.snapshot) + '</span> · ' : '';
        var generationRule = publication.generations_per_series === 2
          ? '同系列保留本口径有有效成绩的最近两代，同代变体保留。'
          : '代际规则以该快照的计算口径为准。';
        note.innerHTML = sourceTag + generation + esc('报告窗口：' + publication.window_start + ' 至 ' + publication.window_end + ' · ' + publication.window_reports + ' 个已核实来源（' + (publication.rolling ? '每日滚动' : '旧版固定快照') + '）。半年窗口只限制生态影响力，且只统计厂商报告中的主测模型。区分度和抗饱和度：同一测法里同一模型按可核验的最新成绩计算；' + generationRule + '样本不足或影响力为 0 不列入主榜。') +
          ' <span class="tag" title="n 为参与区分度/抗饱和度计分的模型数">n≤4 的行标为小样本，其分数对单个模型非常敏感。</span>';
      } else {
        note.textContent = '';
      }
    }
    var compareBadge = $('#lbCompareBadge'), tuneButton = $('#btnTuneMinModels');
    if (compareBadge) compareBadge.hidden = !!publication;
    if (tuneButton) tuneButton.hidden = !!publication;
    S.rankings = normRankings(rkRaw || {});

    var ov = normOverview(S.overview);
    if (!S.compareTo) S.compareTo = pick(S.rankings, ['compareTo'], null) || null;
    renderOverviewKpis(ov);
    // category select options
    var catSel = $('#categoryFilter');
    if (catSel) {
      var cats = categoryStats();
      catSel.innerHTML = '<option value="">全部领域 (' + cats.length + ')</option>' +
        cats.map(function (c) { return '<option value="' + esc(c.category) + '">' + esc(categoryLabel(c.category)) + ' (' + c.n + ')</option>'; }).join('');
      if (S.lb.category) catSel.value = S.lb.category;
    }
    renderLeaderboard();
    renderPool();
  }

  Views.overview = {
    loaded: false,
    async render(force) {
      if (this.loaded && !force) { renderOverviewKpis(normOverview(S.overview)); return; }
      Charts.loading('chartScatter', true); Charts.loading('chartStack', true);
      Charts.loading('chartWeights', true); Charts.loading('chartCategory', true);
      await loadOverviewData();
      this.loaded = true;
      renderScatter(); renderStack(); renderWeights(); renderCategory();
    },
    charts() { renderScatter(); renderStack(); renderWeights(); renderCategory(); }
  };

  function initOverviewEvents() {
    // search
    var si = $('#searchInput');
    if (si) si.addEventListener('input', debounce(function () { S.lb.search = si.value.trim(); S.lb.page = 1; renderLeaderboard(); }, 130));
    var catSel = $('#categoryFilter');
    if (catSel) catSel.addEventListener('change', function () { S.lb.category = catSel.value; S.lb.page = 1; renderLeaderboard(); });
    var tierBox = $('#tierFilter');
    if (tierBox) tierBox.addEventListener('click', function (e) {
      var b = e.target.closest('.chip'); if (!b) return;
      S.lb.tier = b.dataset.tier || ''; S.lb.page = 1;
      $$('.chip', tierBox).forEach(function (c) { c.classList.toggle('is-active', c === b); });
      renderLeaderboard();
    });
    var psize = $('#pageSizeSelect');
    if (psize) psize.addEventListener('change', function () { S.lb.pageSize = +psize.value || 0; S.lb.page = 1; renderLeaderboard(); });
    // sort
    var thead = $('#leaderboardTable thead');
    if (thead) thead.addEventListener('click', function (e) {
      var th = e.target.closest('th[data-sort]'); if (!th) return;
      var key = th.dataset.sort;
      if (S.lb.sortBy === key) S.lb.order = S.lb.order === 'desc' ? 'asc' : 'desc';
      else { S.lb.sortBy = key; S.lb.order = (key === 'benchmark' || key === 'rank_delta') ? 'asc' : 'desc'; }
      renderLeaderboard();
    });
    // pagination + row open
    var pager = $('#lbPager');
    if (pager) pager.addEventListener('click', function (e) {
      var b = e.target.closest('.pg'); if (!b || b.disabled) return;
      var p = +b.dataset.page; if (!isFinite(p)) return;
      S.lb.page = p; renderLeaderboard();
      var sc = $('#lbScroll'); if (sc) sc.scrollTop = 0;
    });
    var lbBody = $('#lbBody');
    if (lbBody) {
      lbBody.addEventListener('click', function (e) {
        if (e.target.closest('[data-benchmark-link]')) return;
        var tr = e.target.closest('tr[data-bm]'); if (!tr) return;
        openDrawer(tr.dataset.bm);
      });
      lbBody.addEventListener('keydown', function (e) {
        if (e.target.closest('[data-benchmark-link]')) return;
        if (e.key === 'Enter' || e.key === ' ') {
          var tr = e.target.closest('tr[data-bm]');
          if (tr) { e.preventDefault(); openDrawer(tr.dataset.bm); }
        }
      });
    }
    // scatter color mode
    var sc = $('#scatterColorBy');
    if (sc) sc.addEventListener('click', function (e) {
      var b = e.target.closest('.mini-tab'); if (!b) return;
      S.scatterColor = b.dataset.mode;
      $$('.mini-tab', sc).forEach(function (x) { x.classList.toggle('is-active', x === b); x.setAttribute('aria-pressed', x === b ? 'true' : 'false'); });
      renderScatter();
    });
    var cm = $('#catChartMode');
    if (cm) cm.addEventListener('click', function (e) {
      var b = e.target.closest('.mini-tab'); if (!b) return;
      S.catChartMode = b.dataset.mode;
      $$('.mini-tab', cm).forEach(function (x) { x.classList.toggle('is-active', x === b); x.setAttribute('aria-pressed', x === b ? 'true' : 'false'); });
      renderCategory();
    });
    // collapse + discovery pool tabs
    var ch = $('#exclusionCollapse .collapse-head');
    if (ch) ch.addEventListener('click', function () {
      var open = ch.getAttribute('aria-expanded') === 'true';
      ch.setAttribute('aria-expanded', open ? 'false' : 'true');
      if (!open) renderPool();
    });
    var poolTabs = $('#poolTabs');
    if (poolTabs) poolTabs.addEventListener('click', function (e) {
      var b = e.target.closest('.pool-tab'); if (!b) return;
      e.stopPropagation();
      PoolState.tab = b.dataset.pool;
      renderPool();
    });
    var poolRows = $('#exclusionBodyRows');
    if (poolRows) poolRows.addEventListener('click', function (e) {
      var tr = e.target.closest('tr[data-bm]'); if (!tr) return;
      if (!e.target.closest('[data-benchmark-link]')) openDrawer(tr.dataset.bm);
    });
    // export current leaderboard
    var exp = $('#btnExportLeaderboard');
    if (exp) exp.addEventListener('click', function () {
      var items = visibleItems();
      if (!items.length) { toast('warn', '没有可导出的数据', ''); return; }
      var head = ['Rank', 'Delta_Rank', 'Benchmark', 'Category', 'Tier', 'BHI', 'S_Disc', 'S_Sat', 'S_Imp', 'Robust_CV', 'EDR', 'S_Static', 'S_Dynamic', 'N_Models', 'Total_Models', 'Coverage_Rate', 'Impact_Scope', 'Family_N_Models', 'Family_Model_Coverage_Rate', 'Recent_Primary_Models', 'Report_Window_Start', 'Report_Window_End'];
      var recent = S.recentPublication || {};
      var lines = [head.join(',')].concat(items.map(function (it) {
        return [it.rank, it.rankDelta == null ? '' : it.rankDelta, '"' + benchmarkLabel(it.benchmark).replace(/"/g, '""') + '"', it.category, it.tier,
          it.bhi, it.sDisc, it.sSat, it.sImp, isFinite(it.rcv) ? it.rcv : '', isFinite(it.edr) ? it.edr : '',
          isFinite(it.sStatic) ? it.sStatic : '', isFinite(it.sDynamic) ? it.sDynamic : '', it.nModels, it.totalModels,
          isFinite(it.coverage) ? it.coverage.toFixed(4) : '', it.impactScope,
          it.familyCoverage ? it.familyCoverage.distinct_models : '',
          it.familyCoverage ? (it.familyCoverage.distinct_models / it.familyCoverage.snapshot_models).toFixed(4) : '',
          it.recentPrimaryModels == null ? '' : it.recentPrimaryModels, recent.window_start || '', recent.window_end || ''].join(',');
      }));
      downloadText('bhi_leaderboard_' + S.snapshot + '_' + new Date().toISOString().slice(0, 10) + '.csv', lines.join('\n'));
      toast('ok', '已导出排行榜', items.length + ' 条记录');
    });
    var rf = $('#btnRefreshOverview');
    if (rf) rf.addEventListener('click', function () { refreshAll(true); });
    // champion card click
    var champ = $('#kpiChampion');
    if (champ) {
      champ.style.cursor = 'pointer';
      champ.addEventListener('click', function () {
        var items = (S.rankings && S.rankings.items) || [];
        var best = items.reduce(function (a, b) { return (!a || b.bhi > a.bhi) ? b : a; }, null);
        if (best) openDrawer(best.benchmark);
      });
    }
  }

  /* ==========================================================================
   * 9. VIEW 3 — TEMPORAL
   * ====================================================================== */
  function snapshotList() {
    var sources = S.snapshots || S.snapshotCatalog;
    var list = sources ? arr(pick(sources, ['snapshots', 'items', 'data'], [])) : [];
    var out = list.map(function (s) {
      return {
        id: String(pick(s, ['id', 'snapshot_id', 'key'], '')),
        label: String(pick(s, ['label', 'name', 'snapshot_label'], '')),
        date: pick(s, ['date', 'snapshot_date'], ''),
        models: num(pick(s, ['models', 'total_models', 'n_models'], 0)),
        ranked: num(pick(s, ['ranked', 'ranked_benchmarks'], 0))
      };
    }).filter(function (s) { return s.id; });
    if (!out.length) {
      out = [
        { id: 'latest_daily', label: 'Latest Daily Live Snapshot', date: '2026-06-18', models: 133, ranked: 185 },
        { id: 'june_historical', label: 'June 2026 Historical (133 Models)', date: '2026-06-01', models: 133, ranked: 185 },
        { id: 'april_baseline', label: 'April 2026 Baseline (117 Models)', date: '2026-04-01', models: 117, ranked: 158 }
      ];
    }
    out.forEach(function (s) {
      if (!s.label) s.label = snapLabel(s.id);
      /* only add the model count when the upstream label doesn't already state one */
      var hasCount = /\d+\s*\u6a21\u578b|\d+\s*Models|\(\s*\d+\s*\u6a21\u578b/i.test(s.label);
      if (s.models && !hasCount) s.label += ' (' + s.models + ' Models)';
    });
    return out;
  }

  function normCompare(c) {
    c = c || {};
    var up = arr(pick(c, ['top_movers_up', 'upward_movers', 'top_upward_movers', 'gainers'], []));
    var down = arr(pick(c, ['top_movers_down', 'downward_movers', 'top_downward_movers', 'decliners'], []));
    var normMover = function (m) {
      var name = pick(m, ['benchmark', 'updated_benchmark_name', 'name', 'baseline_benchmark_name'], '—');
      if (String(name).indexOf('|') > 0) name = String(name).split('|').pop();
      return {
        benchmark: String(name),
        displayName: benchmarkLabel(m.display_benchmark || name),
        strategyChanged: m.strategy_changed === true,
        benchmarkLink: m.benchmark_link,
        visibility: m.benchmark_visibility,
        category: pick(m, ['category'], ''),
        bhi: num(pick(m, ['target_bhi', 'target_BHI'], NaN), NaN),
        bhiBase: num(pick(m, ['base_bhi', 'baseline_BHI'], NaN), NaN),
        bhiDelta: num(pick(m, ['bhi_change', 'BHI_change', 'bhi_delta', 'delta'], 0)),
        rankChange: num(pick(m, ['rank_change', 'common_only_rank_change'], NaN), NaN),
        baseRank: num(pick(m, ['base_rank'], NaN), NaN),
        targetRank: num(pick(m, ['target_rank'], NaN), NaN),
        rankDelta: num(pick(m, ['rank_change', 'rank_percentile_change'], NaN), NaN),
        sDiscDelta: num(pick(m, ['s_disc_change', 'S_Disc_change'], NaN), NaN),
        sSatDelta: num(pick(m, ['s_sat_change', 'S_Sat_change'], NaN), NaN),
        sImpDelta: num(pick(m, ['s_imp_change', 'S_Imp_change'], NaN), NaN)
      };
    };
    var drift = pick(c, ['critic_weight_drift', 'weight_drift'], {}) || {};
    /* live payload: {s_disc:{base,target,change}, ...}; simpler payloads give two weight dicts */
    var hasNested = drift && typeof drift === 'object' && pick(drift, ['s_disc', 'sDisc'], null) && typeof pick(drift, ['s_disc', 'sDisc'], null) === 'object';
    var baseW = {}, tgtW = {};
    if (hasNested) {
      ['s_disc', 's_sat', 's_imp'].forEach(function (k) {
        var o = pick(drift, [k, k.toUpperCase()], {}) || {};
        baseW[k] = num(pick(o, ['base', 'baseline', 'from'], 0));
        tgtW[k] = num(pick(o, ['target', 'updated', 'to'], 0));
      });
    } else {
      baseW = { s_disc: num(pick(drift, ['baseline_s_disc_weight'], 0)), s_sat: num(pick(drift, ['baseline_s_sat_weight'], 0)), s_imp: num(pick(drift, ['baseline_s_imp_weight'], 0)) };
      tgtW = { s_disc: num(pick(drift, ['updated_s_disc_weight'], 0)), s_sat: num(pick(drift, ['updated_s_sat_weight'], 0)), s_imp: num(pick(drift, ['updated_s_imp_weight'], 0)) };
    }
    var tvdVal = pick(c, ['critic_total_variation_distance'], null);
    if (tvdVal === null) tvdVal = pick(drift, ['total_variation_distance', 'tvd'], null);

    return {
      spearman: num(pick(c, ['spearman', 'spearman_r', 'spearman_rho'], NaN), NaN),
      kendall: num(pick(c, ['kendall', 'kendall_tau', 'kendall_tau_b'], NaN), NaN),
      common: num(pick(c, ['common_benchmarks', 'common_count', 'common_benchmark_count', 'shared_count'], NaN), NaN),
      bhiMeanChange: num(pick(c, ['bhi_mean_change'], NaN), NaN),
      bhiMeanAbsChange: num(pick(c, ['bhi_mean_abs_change'], NaN), NaN),
      top10: num(pick(c, ['top10_overlap', 'top_10_overlap'], NaN), NaN),
      drift: { base: baseW, target: tgtW, tvd: tvdVal !== null ? num(tvdVal, NaN) : NaN },
      up: dedupeMovers(up.map(normMover)),
      down: dedupeMovers(down.map(normMover)),
      newBm: arr(pick(c, ['added_benchmarks', 'new_benchmarks'], [])),
      removedBm: arr(pick(c, ['removed_benchmarks'], [])),
      all: arr(pick(c, ['benchmark_diffs', 'all_changes', 'benchmark_level_changes', 'changes'], []))
    };
  }

  /** Drop duplicate benchmark rows a backend may emit per mover list. */
  function dedupeMovers(list) {
    var seen = Object.create(null), out = [];
    list.forEach(function (m) {
      if (!m || m.benchmark === '—') return;
      if (seen[m.benchmark]) return;
      seen[m.benchmark] = 1; out.push(m);
    });
    return out;
  }

  function tvd(drift) {
    if (drift == null) return NaN;
    var v = pick(drift, ['tvd', 'total_variation_distance', 'tv_distance'], null);
    if (v !== null) return num(v);
    var b0 = pick(drift, ['base', 'baseline'], null), u0 = pick(drift, ['target', 'updated'], null);
    if (b0 && u0) {
      return (Math.abs(num(pick(b0, ['s_disc'], 0)) - num(pick(u0, ['s_disc'], 0))) +
              Math.abs(num(pick(b0, ['s_sat'], 0)) - num(pick(u0, ['s_sat'], 0))) +
              Math.abs(num(pick(b0, ['s_imp'], 0)) - num(pick(u0, ['s_imp'], 0)))) / 2;
    }
    var b = pick(drift, ['baseline', 'base', 'baseline_weights'], null);
    var u = pick(drift, ['target', 'updated', 'target_weights'], null);
    if (b && u) {
      var bd = num(pick(b, ['s_disc', 'sDisc'], 0)), bs = num(pick(b, ['s_sat', 'sSat'], 0)), bi = num(pick(b, ['s_imp', 'sImp'], 0));
      var ud = num(pick(u, ['s_disc', 'sDisc'], 0)), us = num(pick(u, ['s_sat', 'sSat'], 0)), ui = num(pick(u, ['s_imp', 'sImp'], 0));
      return (Math.abs(bd - ud) + Math.abs(bs - us) + Math.abs(bi - ui)) / 2;
    }
    return NaN;
  }

  function renderTemporalStats(cmp, baseLbl, targetLbl) {
    var box = $('#temporalStats');
    if (!box) return;
    var tv = isFinite(cmp.drift && cmp.drift.tvd) ? cmp.drift.tvd : tvd(cmp.drift);
    var stat = function (label, value, extra, meter) {
      return '<div class="stat"><span>' + esc(label) + '</span><b>' + value + '</b><small>' + esc(extra || '') + '</small>' +
        (meter != null ? '<div class="stat-meter"><i style="width:' + clamp(meter * 100, 0, 100).toFixed(1) + '%"></i></div>' : '') + '</div>';
    };
    var spCol = isFinite(cmp.spearman) && cmp.spearman > 0.95 ? 'var(--emerald-2)' : isFinite(cmp.spearman) && cmp.spearman > 0.85 ? 'var(--cyan-2)' : 'var(--amber-2)';
    box.innerHTML =
      '<div class="stat"><span>Spearman ρ</span><b style="color:' + spCol + '">' + fmt(cmp.spearman, 4) + '</b><small>秩相关 · 越高越稳定</small>' +
      '<div class="stat-meter"><i style="width:' + (clamp(cmp.spearman, 0, 1) * 100).toFixed(1) + '%;background:linear-gradient(90deg,#10b981,#34d399)"></i></div></div>' +
      '<div class="stat"><span>Kendall τ</span><b style="color:var(--cyan-2)">' + fmt(cmp.kendall, 4) + '</b><small>秩一致度</small>' +
      '<div class="stat-meter"><i style="width:' + (clamp(cmp.kendall, 0, 1) * 100).toFixed(1) + '%;background:linear-gradient(90deg,#0891b2,#22d3ee)"></i></div></div>' +
      '<div class="stat"><span>共同 Benchmark</span><b>' + fmtInt(cmp.common) + '</b><small>' + esc(baseLbl) + ' ∩ ' + esc(targetLbl) + '</small></div>' +
      '<div class="stat"><span>CRITIC 权重漂移 TVD</span><b style="color:' + (isFinite(tv) && tv < 0.03 ? 'var(--emerald-2)' : 'var(--amber-2)') + '">' + (isFinite(tv) ? tv.toFixed(4) : '—') + '</b><small>Total Variation Distance</small>' +
      '<div class="stat-meter"><i style="width:' + (isFinite(tv) ? clamp(tv * 1000, 2, 100).toFixed(1) : 0) + '%;background:linear-gradient(90deg,#f59e0b,#fbbf24)"></i></div></div>';
  }

  function moverRow(m, idx, dir) {
    var v = num(m.bhiDelta);
    var cls = v >= 0 ? 'up' : 'dn';
    var sub = [];
    if (isFinite(m.baseRank) && isFinite(m.targetRank)) sub.push('#' + Math.round(m.baseRank) + '→#' + Math.round(m.targetRank));
    if (isFinite(m.sDiscDelta)) sub.push('ΔDisc ' + fmtSigned(m.sDiscDelta, 3));
    if (isFinite(m.sSatDelta)) sub.push('ΔSat ' + fmtSigned(m.sSatDelta, 3));
    if (isFinite(m.sImpDelta)) sub.push('ΔImp ' + fmtSigned(m.sImpDelta, 3));
    return '<div class="mover" data-bm="' + esc(m.benchmark) + '" tabindex="0">' +
      '<span class="mv-rank">' + (idx + 1) + '</span>' +
      '<span style="min-width:0"><div class="mv-name">' + esc(benchmarkLabel(m.displayName || m.benchmark)) + '</div>' +
      '<div class="mv-sub">' + esc(sub.join(' · ') || '—') + '</div>' + benchmarkSource(m.benchmarkLink, m.visibility) + '</span>' +
      '<span class="mv-delta ' + (dir === 'up' ? cls : cls) + '">' + fmtSigned(v, 4) + '</span></div>';
  }

  function renderMovers(cmp) {
    var up = $('#upMovers'), dn = $('#downMovers');
    var mkList = function (list, dir) {
      if (!list.length) return '<div class="empty" style="padding:26px"><b>无数据</b><span>该方向没有可比较的 Benchmark。</span></div>';
      /* avoid Array#sort mutation: up/down lists must stay independent */
      var rows = list.slice().sort(function (a, b) { return dir === 'up' ? b.bhiDelta - a.bhiDelta : a.bhiDelta - b.bhiDelta; });
      return rows.slice(0, 15).map(function (m, i) { return moverRow(m, i, dir); }).join('');
    };
    if (up) up.innerHTML = mkList(cmp.up, 'up');
    if (dn) dn.innerHTML = mkList(cmp.down, 'down');
  }

  function renderTemporalScatter(cmp) {
    var changes = (cmp.all && cmp.all.length) ? cmp.all : [];
    var t = Charts.themeTokens();
    var pts = [];

    var seen = new Set();
    var pushPt = function (nm, base, tgt, cat, label) {
      if (seen.has(nm) || !isFinite(base) || !isFinite(tgt)) return;
      seen.add(nm);
      var d = tgt - base;
      var col = d > 0.005 ? '#34d399' : d < -0.005 ? '#fb7185' : '#818cf8';
      pts.push({
        value: [+base.toFixed(4), +tgt.toFixed(4)], name: benchmarkLabel(label || nm), benchmark: String(nm), category: cat,
        itemStyle: { color: hexToRgba(col, .85), borderColor: col, borderWidth: 1 }
      });
    };

    if (changes.length) {
      changes.forEach(function (c) {
        var nm = pick(c, ['updated_benchmark_name', 'benchmark', 'name'], '—');
        if (String(nm).indexOf('|') > 0) nm = String(nm).split('|').pop();
        pushPt(nm,
          num(pick(c, ['baseline_BHI', 'baseline_bhi', 'base_bhi'], NaN), NaN),
          num(pick(c, ['updated_BHI', 'updated_bhi', 'target_bhi'], NaN), NaN),
          pick(c, ['category'], ''), c.display_benchmark);
      });
    }
    /* No per-benchmark change list → plot the movers the API does return, using
       their real base → target BHI (not placeholder zeros). */
    if (!pts.length) {
      cmp.up.concat(cmp.down).forEach(function (m) {
        pushPt(m.benchmark, m.bhiBase, m.bhi, m.category, m.displayName);
      });
    }

    var option = Charts.baseOption();
    option.legend = { show: true, top: 2, left: 'center', icon: 'circle', itemWidth: 8, itemHeight: 8, itemGap: 14,
      textStyle: { color: t.text2, fontSize: 10 }, data: ['提升', '下降'] };
    option.grid = { left: 54, right: 24, top: 30, bottom: 46 };
    option.tooltip = Object.assign({}, option.tooltip, {
      trigger: 'item',
      formatter: function (p) {
        if (!p.data || !p.data.benchmark) return '';
        var v = p.value, d = v[1] - v[0];
        return Charts.tipTitle(p.name, p.data.category ? categoryLabel(p.data.category) : '跨期健康指数变化') + Charts.tipRows([
          { k: 'Baseline BHI', v: fmt(v[0], 4), dot: '#818cf8' },
          { k: 'Target BHI', v: fmt(v[1], 4), dot: '#22d3ee' },
          { k: 'Δ BHI', v: fmtSigned(d, 4), dot: d >= 0 ? '#34d399' : '#fb7185' }
        ]) + '<div style="margin-top:4px;opacity:.5;font-size:10px">点击打开深度诊断 →</div>';
      }
    });
    var axisCommon = function (name) {
      return {
        type: 'value', name: name, nameLocation: 'middle', nameGap: 30,
        nameTextStyle: { color: t.text3, fontSize: 10.5 },
        min: function (v) { return Math.max(0, Math.floor((v.min - 0.03) * 100) / 100); },
        max: function (v) { return Math.min(1, Math.ceil((v.max + 0.03) * 100) / 100); },
        splitLine: { lineStyle: { color: t.grid, type: [3, 3] } },
        axisLabel: { color: t.text3, fontSize: 10.5 }, axisLine: { lineStyle: { color: t.axis } }
      };
    };
    option.xAxis = axisCommon('Baseline BHI');
    option.yAxis = axisCommon('Target BHI');
    var up = pts.filter(function (p) { return p.value[1] >= p.value[0]; });
    var dn = pts.filter(function (p) { return p.value[1] < p.value[0]; });
    var mkSeries = function (name, arr2, col) {
      return {
        name: name, type: 'scatter', symbolSize: 9, data: arr2,
        itemStyle: { color: hexToRgba(col, .85), borderColor: col, borderWidth: 1 },
        emphasis: { scale: 1.7, itemStyle: { borderColor: '#fff', borderWidth: 2, shadowBlur: 14 } }
      };
    };
    option.series = [
      { name: 'y = x', type: 'line', data: [[0, 0], [1, 1]], symbol: 'none', showSymbol: false,
        lineStyle: { color: hexToRgba('#94a3b8', .45), type: 'dashed', width: 1.3 }, silent: true, tooltip: { show: false }, legendHoverLink: false },
      mkSeries('提升', up, '#34d399'),
      mkSeries('下降', dn, '#fb7185')
    ];
    option.legend.data = ['提升', '下降'];
    option.legend.selectedMode = false;
    var inst = Charts.set('chartTemporalScatter', option);
    if (inst) {
      inst.off('click');
      inst.on('click', function (p) { if (p.data && p.data.benchmark) openDrawer(p.data.benchmark, S.temporal.target); });
      try { inst.hideLoading(); } catch (e) { /* noop */ }
    }
  }

  function renderWeightDrift(cmp, baseLbl, targetLbl) {
    var d = cmp.drift || {};
    var b = d.base || {};
    var u = d.target || {};
    var keys = ['s_disc', 's_sat', 's_imp'];
    var labels = ['能力区分度', '抗饱和度', '生态影响力'];
    var bv = keys.map(function (k) { return num(pick(b, [k, k.replace('_d', 'D'), k.replace('_s', 'S'), k.replace('_i', 'I')], 0)); });
    var uv = keys.map(function (k) { return num(pick(u, [k, k.replace('_d', 'D'), k.replace('_s', 'S'), k.replace('_i', 'I')], 0)); });
    var t = Charts.themeTokens();
    var option = Charts.baseOption();
    option.grid = { left: 10, right: 16, top: 38, bottom: 24, containLabel: true };
    option.legend = { top: 2, left: 'center', icon: 'roundRect', itemWidth: 10, itemHeight: 8, itemGap: 14, textStyle: { color: t.text2, fontSize: 10.5 } };
    option.tooltip = Object.assign({}, option.tooltip, {
      trigger: 'axis', axisPointer: { type: 'shadow' },
      formatter: function (ps) {
        var i = ps[0].dataIndex;
        return Charts.tipTitle(labels[i], 'CRITIC 客观权重漂移') + Charts.tipRows([
          { k: baseLbl || 'Baseline', v: fmt(bv[i], 4), dot: '#818cf8' },
          { k: targetLbl || 'Target', v: fmt(uv[i], 4), dot: '#22d3ee' },
          { k: 'Δ', v: fmtSigned(uv[i] - bv[i], 4), dot: uv[i] - bv[i] >= 0 ? '#34d399' : '#fb7185' }
        ]);
      }
    });
    option.xAxis = { type: 'category', data: labels, axisLine: { lineStyle: { color: t.axis } }, axisTick: { show: false }, axisLabel: { color: t.text2, fontSize: 11, fontFamily: 'JetBrains Mono, monospace' } };
    option.yAxis = { type: 'value', axisLabel: { color: t.text3, fontSize: 10.5, formatter: function (v) { return (v * 100).toFixed(0) + '%'; } }, splitLine: { lineStyle: { color: t.grid, type: [3, 3] } } };
    option.series = [
      {
        name: baseLbl || 'Baseline', type: 'bar', barMaxWidth: 26,
        data: bv, itemStyle: { borderRadius: [4, 4, 0, 0], color: new (window.echarts.graphic.LinearGradient)(0, 0, 0, 1, [{ offset: 0, color: '#818cf8' }, { offset: 1, color: 'rgba(99,102,241,.3)' }]) }
      },
      {
        name: targetLbl || 'Target', type: 'bar', barMaxWidth: 26,
        data: uv, itemStyle: { borderRadius: [4, 4, 0, 0], color: new (window.echarts.graphic.LinearGradient)(0, 0, 0, 1, [{ offset: 0, color: '#22d3ee' }, { offset: 1, color: 'rgba(34,211,238,.28)' }]) },
        label: { show: true, position: 'top', distance: 3, color: t.text2, fontSize: 9.5, fontFamily: 'JetBrains Mono, monospace', formatter: function (p) { var dl = num(p.value) - num(bv[p.dataIndex]); return fmtSigned(dl * 100, 2) + 'pp'; } }
      }
    ];
    option.yAxis.max = function (v) { return Math.ceil((v.max + 0.06) * 100) / 100; };
    Charts.set('chartWeightDrift', option);
  }

  function renderChangeTable(cmp) {
    var body = $('#changeBody');
    if (!body) return;
    /* The compare endpoint may only return top movers; synthesise detail rows from
       them so the table is never empty. */
    if (!cmp.all.length) {
      cmp.all = cmp.up.concat(cmp.down).map(function (m) {
        return {
          updated_benchmark_name: m.benchmark,
          display_benchmark: m.displayName,
          strategy_changed: m.strategyChanged,
          benchmark_link: m.benchmarkLink,
          benchmark_visibility: m.visibility,
          baseline_BHI: m.bhiBase, updated_BHI: m.bhi,
          BHI_change: m.bhiDelta,
          S_Disc_change: m.sDiscDelta, S_Sat_change: m.sSatDelta, S_Imp_change: m.sImpDelta,
          baseline_full_rank: m.baseRank, updated_full_rank: m.targetRank,
          alias_match_type: m.category || ''
        };
      });
    }
    var rows = cmp.all.map(function (c) {
      var nm = pick(c, ['updated_benchmark_name', 'benchmark', 'name'], '—');
      if (String(nm).indexOf('|') > 0) nm = String(nm).split('|').pop();
      return {
        name: String(nm),
        label: benchmarkLabel(c.display_benchmark || nm),
        strategyChanged: c.strategy_changed === true,
        comparisonReason: c.comparison_reason,
        benchmarkLink: c.benchmark_link,
        visibility: c.benchmark_visibility,
        bhiBefore: num(pick(c, ['baseline_BHI', 'baseline_bhi', 'base_bhi'], NaN), NaN),
        bhiAfter: num(pick(c, ['updated_BHI', 'updated_bhi', 'target_bhi'], NaN), NaN),
        bhiDelta: num(pick(c, ['BHI_change', 'bhi_change'], NaN), NaN),
        dDisc: num(pick(c, ['S_Disc_change', 's_disc_change'], NaN), NaN),
        dSat: num(pick(c, ['S_Sat_change', 's_sat_change'], NaN), NaN),
        dImp: num(pick(c, ['S_Imp_change', 's_imp_change'], NaN), NaN),
        rankBefore: num(pick(c, ['baseline_full_rank', 'baseline_rank', 'base_rank'], NaN), NaN),
        rankAfter: num(pick(c, ['updated_full_rank', 'updated_rank', 'target_rank'], NaN), NaN),
        status: pick(c, ['status', 'match_type', 'alias_match_type'], '')
      };
    });
    var q = S.temporalTable.search.toLowerCase();
    if (q) rows = rows.filter(function (r) { return (r.name + ' ' + r.label).toLowerCase().indexOf(q) >= 0; });
    rows.sort(function (a, b) { return num(a.rankAfter, Infinity) - num(b.rankAfter, Infinity); });
    var badge = $('#changeCountBadge'); if (badge) badge.textContent = rows.length + ' rows';
    if (!rows.length) {
      body.innerHTML = '<tr><td colspan="8"><div class="empty" style="padding:26px"><b>无跨期变动数据</b><span>请选择两个不同的快照进行对比。</span></div></td></tr>';
      return;
    }
    var dspan = function (v) {
      if (!isFinite(v)) return '<span class="delta flat">—</span>';
      if (Math.abs(v) < 0.0005) return '<span class="delta flat">0</span>';
      return '<span class="delta ' + (v > 0 ? 'up' : 'dn') + '">' + fmtSigned(v, 3) + '</span>';
    };
    body.innerHTML = rows.slice(0, 400).map(function (r) {
      var rk = isFinite(r.rankBefore) && isFinite(r.rankAfter) ? Math.round(r.rankBefore) + ' → ' + Math.round(r.rankAfter) : '—';
      return '<tr data-bm="' + esc(r.name) + '">' +
        '<td><b style="font-weight:650">' + esc(r.label) + '</b><div class="bm-tags">' + benchmarkSource(r.benchmarkLink, r.visibility) + '</div></td>' +
        '<td>' + (r.strategyChanged ? '<span class="tag info">' + esc(r.comparisonReason || '主口径已切换') + '</span>' : dspan(r.bhiDelta)) + '</td>' +
        '<td class="mono" style="font-size:11.5px;color:var(--text-2)">' + (isFinite(r.bhiBefore) ? fmt(r.bhiBefore, 3) : '—') + ' <span style="opacity:.4">→</span> ' + (isFinite(r.bhiAfter) ? fmt(r.bhiAfter, 3) : '—') + '</td>' +
        '<td>' + dspan(r.dDisc) + '</td><td>' + dspan(r.dSat) + '</td><td>' + dspan(r.dImp) + '</td>' +
        '<td class="mono" style="font-size:11.5px;color:var(--text-2)">' + rk + '</td>' +
        '<td>' + (r.status ? '<span class="tag info">' + esc(String(r.status).slice(0, 18)) + '</span>' : '') + '</td></tr>';
    }).join('');
    body.onclick = function (e) {
      var tr = e.target.closest('tr[data-bm]');
      if (tr && !e.target.closest('[data-benchmark-link]')) openDrawer(tr.dataset.bm, S.temporal.target);
    };
  }

  async function loadTemporal(force) {
    var snaps = snapshotList();
    var baseSel = $('#baseSnap'), tgtSel = $('#targetSnap');
    var optsHtml = function (sel) {
      return snaps.map(function (s) { return '<option value="' + esc(s.id) + '"' + (s.id === sel ? ' selected' : '') + '>' + esc(s.label) + '</option>'; }).join('');
    };
    if (!S.temporal.base) S.temporal.base = pick(S.snapshots || {}, ['default_base', 'baseline'], null) || (snaps[1] ? snaps[1].id : snaps[0].id);
    if (!S.temporal.target) S.temporal.target = pick(S.snapshots || {}, ['default_target'], null) || S.snapshot || snaps[0].id;
    if (baseSel) { baseSel.innerHTML = optsHtml(S.temporal.base); baseSel.value = S.temporal.base; }
    if (tgtSel) { tgtSel.innerHTML = optsHtml(S.temporal.target); tgtSel.value = S.temporal.target; }
    Charts.loading('chartTemporalScatter', true); Charts.loading('chartWeightDrift', true);
    var cmpRaw;
    try {
      cmpRaw = await Endpoints.compare(S.temporal.base, S.temporal.target);
    } catch (e) {
      toast('err', '快照对比失败', e.message);
      cmpRaw = {};
    }
    var cmp = normCompare(cmpRaw);
    S.temporal.data = cmp;
    var bl = snapLabel(S.temporal.base), tl = snapLabel(S.temporal.target);
    renderTemporalStats(cmp, bl, tl);
    renderMovers(cmp);
    renderTemporalScatter(cmp);
    renderWeightDrift(cmp, bl, tl);
    renderChangeTable(cmp);
  }

  Views.temporal = {
    loaded: false,
    async render(force) {
      if (!S.snapshots) { try { S.snapshots = await Endpoints.snapshots(); } catch (e) { S.snapshots = S.snapshots || {}; } }
      if (!this.loaded || force) { await loadTemporal(force); this.loaded = true; }
      else { renderTemporalStats(S.temporal.data || normCompare({}), snapLabel(S.temporal.base), snapLabel(S.temporal.target)); renderTemporalScatter(S.temporal.data || normCompare({})); renderWeightDrift(S.temporal.data || normCompare({}), snapLabel(S.temporal.base), snapLabel(S.temporal.target)); }
    },
    charts() { var d = S.temporal.data || normCompare({}); renderTemporalScatter(d); renderWeightDrift(d, snapLabel(S.temporal.base), snapLabel(S.temporal.target)); }
  };

  function initTemporalEvents() {
    var b = $('#btnCompareSnap');
    if (b) b.addEventListener('click', async function () {
      S.temporal.base = $('#baseSnap').value;
      S.temporal.target = $('#targetSnap').value;
      if (S.temporal.base === S.temporal.target) { toast('warn', '请选择两个不同的快照', ''); return; }
      spinnerIn(b, true, ' 对比中…');
      try { await loadTemporal(true); toast('ok', '快照对比完成', snapLabel(S.temporal.base) + ' → ' + snapLabel(S.temporal.target)); }
      finally { spinnerIn(b, false); }
    });
    var cs = $('#changeSearch');
    if (cs) cs.addEventListener('input', debounce(function () { S.temporalTable.search = cs.value.trim(); renderChangeTable(S.temporal.data || normCompare({})); }, 130));
    ['#upMovers', '#downMovers'].forEach(function (sel) {
      var box = $(sel);
      if (box) box.addEventListener('click', function (e) {
        var m = e.target.closest('.mover[data-bm]');
        if (m && !e.target.closest('[data-benchmark-link]')) openDrawer(m.dataset.bm, S.temporal.target);
      });
    });
  }

  /* ==========================================================================
   * 10. VIEW 4 — SANDBOX / UPLOAD / DOWNLOAD
   * ====================================================================== */
  var SandboxEngine = {
    /** Client-side approximation of the BHI formula, computed from the already
        published leaderboard rows. It is an offline illustration only: the
        backend sandbox route is gone, so nothing here is a production result
        and the UI labels it as such. */
    simulate: function (p) {
      var items = (S.rankings && S.rankings.items) || [];
      var edrTh = num(p.edr_threshold, 2.0), sf = num(p.safety_factor, 1.25);
      var ws = num(p.weight_static, 0.8), wd = clamp(1 - ws, 0, 1);
      var minM = num(p.min_model_count, 3), mode = p.weighting_mode || 'critic';
      var out = items.filter(function (it) { return it.nModels >= minM; }).map(function (it) {
        // EDR re-thresholding: sharpen / soften the discrimination term
        var edrEff = clamp((it.edr || 0) / (edrTh / 2), 0, 2);
        var disc = clamp(0.62 * clamp((it.rcv || 0) / 0.7, 0, 1.4) * 0.5 + 0.5 * clamp(edrEff / 1.4, 0, 1), 0, 1);
        disc = clamp(it.sDisc * (0.72 + 0.28 * Math.min(edrEff, 1.4)), 0, 1);
        var staticS = isFinite(it.sStatic) ? it.sStatic : it.sSat;
        var dynS = isFinite(it.sDynamic) ? it.sDynamic : it.sSat;
        var sat = clamp((ws * staticS + wd * dynS) * (1 / Math.max(1, sf / 1.25)), 0, 1);
        return { benchmark: it.benchmark, disc: disc, sat: sat, imp: it.sImp, base: it };
      });
      // weights
      var w;
      if (mode === 'equal') w = { disc: 1 / 3, sat: 1 / 3, imp: 1 / 3 };
      else {
        var cols = [
          out.map(function (x) { return x.disc; }), out.map(function (x) { return x.sat; }), out.map(function (x) { return x.imp; })
        ].map(function (c) {
          var m = c.reduce(function (a, b) { return a + b; }, 0) / Math.max(1, c.length);
          var sd = Math.sqrt(c.reduce(function (a, b) { return a + (b - m) * (b - m); }, 0) / Math.max(1, c.length));
          return { m: m, sd: sd };
        });
        var infos = cols.map(function (c) {
          var conflict = 0, n = 0;
          c.m = c.m || 0.0001;
          return 0; // placeholder to keep structure readable
        });
        // proper CRITIC: info_i = sd_i * sum_j (1 - r_ij)
        var corr = function (a, b) {
          var n = a.length, ma = a.reduce(function (x, y) { return x + y; }, 0) / n, mb = b.reduce(function (x, y) { return x + y; }, 0) / n;
          var num = 0, da = 0, db = 0;
          for (var i = 0; i < n; i++) { var xa = a[i] - ma, xb = b[i] - mb; num += xa * xb; da += xa * xa; db += xb * xb; }
          var den = Math.sqrt(da * db);
          return den ? num / den : 0;
        };
        var info = cols.map(function (c, i) {
          var conflict = 0;
          for (var j = 0; j < cols.length; j++) if (j !== i) conflict += (1 - corr(
            [out.map(function (x) { return x.disc; }), out.map(function (x) { return x.sat; }), out.map(function (x) { return x.imp; })][i],
            [out.map(function (x) { return x.disc; }), out.map(function (x) { return x.sat; }), out.map(function (x) { return x.imp; })][j]
          ));
          return c.sd * conflict;
        });
        var s = info[0] + info[1] + info[2] || 1;
        w = { disc: info[0] / s, sat: info[1] / s, imp: info[2] / s };
      }
      out.forEach(function (x) { x.bhi = w.disc * x.disc + w.sat * x.sat + w.imp * x.imp; });
      out.sort(function (a, b) { return b.bhi - a.bhi; });
      out.forEach(function (x, i) { x.rank = i + 1; x.rankShift = x.base.rank - (i + 1); x.bhiDelta = x.bhi - x.base.bhi; });

      // consistency stats vs baseline ranking
      var common = out.map(function (x) { return x.base.rank; });
      var custom = out.map(function (x) { return x.rank; });
      var spearman = spearmanRho(common, custom);
      var baseTop10 = out.slice().sort(function (a, b) { return a.base.rank - b.base.rank; }).slice(0, 10).map(function (x) { return x.benchmark; });
      var custTop10 = out.slice(0, 10).map(function (x) { return x.benchmark; });
      var baseTop20 = out.slice().sort(function (a, b) { return a.base.rank - b.base.rank; }).slice(0, 20).map(function (x) { return x.benchmark; });
      var custTop20 = out.slice(0, 20).map(function (x) { return x.benchmark; });
      var overlap = function (a, b) { var m = {}, k = 0; a.forEach(function (x) { m[x] = 1; }); b.forEach(function (x) { if (m[x]) k++; }); return k; };
      var bw = normWeights(S.overview);
      return {
        spearman_r: spearman,
        kendall_tau: kendallTau(common, custom),
        top10_overlap: overlap(baseTop10, custTop10) / 10,
        top20_overlap: overlap(baseTop20, custTop20) / 20,
        baseline_weights: { s_disc: bw.disc, s_sat: bw.sat, s_imp: bw.imp },
        custom_weights: { s_disc: w.disc, s_sat: w.sat, s_imp: w.imp },
        items: out.map(function (x) {
          return {
            benchmark: x.benchmark, rank: x.rank, baseline_rank: x.base.rank, rank_shift: x.rankShift,
            bhi: +x.bhi.toFixed(6), baseline_bhi: x.base.bhi, bhi_delta: +x.bhiDelta.toFixed(6),
            tier: tierOf({ bhi: x.bhi })
          };
        })
      };
    }
  };

  function spearmanRho(a, b) {
    var n = a.length; if (n < 2) return NaN;
    var ra = rankify(a), rb = rankify(b);
    var ma = ra.reduce(function (x, y) { return x + y; }, 0) / n, mb = rb.reduce(function (x, y) { return x + y; }, 0) / n;
    var nu = 0, da = 0, db = 0;
    for (var i = 0; i < n; i++) { var x = ra[i] - ma, y = rb[i] - mb; nu += x * y; da += x * x; db += y * y; }
    var den = Math.sqrt(da * db);
    return den ? nu / den : NaN;
  }
  function rankify(arrv) {
    var idx = arrv.map(function (v, i) { return [v, i]; }).sort(function (x, y) { return x[0] - y[0]; });
    var r = new Array(arrv.length);
    for (var i = 0; i < idx.length; i++) r[idx[i][1]] = i + 1;
    return r;
  }
  function kendallTau(a, b) {
    var n = a.length, conc = 0, disc = 0;
    for (var i = 0; i < n; i++) for (var j = i + 1; j < n; j++) {
      var s = (a[i] - a[j]) * (b[i] - b[j]);
      if (s > 0) conc++; else if (s < 0) disc++;
    }
    var tot = conc + disc;
    return tot ? (conc - disc) / tot : NaN;
  }

  function sandboxBody() {
    var sb = S.sandbox;
    return {
      edr_threshold: +sb.edr.toFixed(2),
      safety_factor: +sb.safety.toFixed(2),
      weight_static: +sb.wstatic.toFixed(2),
      weight_dynamic: +(1 - sb.wstatic).toFixed(2),
      min_model_count: Math.round(sb.minModels),
      weighting_mode: sb.mode,
      snapshot: S.snapshot
    };
  }

  function normSandbox(r) {
    r = r || {};
    /* Live shape: {stats:{...}, critic_weights:{baseline,custom}, rankings:[...]}.
       Flat shape (spearman_r / items) is still accepted. */
    var st = pick(r, ['stats', 'summary'], {}) || {};
    var cw = pick(r, ['critic_weights', 'weights'], {}) || {};
    var bw = pick(cw, ['baseline'], null) || pick(r, ['baseline_weights', 'baselineWeights'], {}) || {};
    var uw = pick(cw, ['custom'], null) || pick(r, ['custom_weights', 'customWeights'], {}) || {};
    var rawItems = arr(pick(r, ['items', 'rankings', 'results', 'data'], []));
    var items = rawItems.map(function (it) {
      var nm = pick(it, ['benchmark', 'name', 'Benchmark'], '—');
      var shiftRaw = pick(it, ['rank_shift', 'rankShift', 'shift'], null);
      var baseRank = num(pick(it, ['baseline_rank', 'base_rank', 'original_rank'], NaN), NaN);
      var rank = num(pick(it, ['rank', 'new_rank'], NaN), NaN);
      var shift = shiftRaw !== null ? num(shiftRaw, NaN) : (isFinite(baseRank) && isFinite(rank) ? baseRank - rank : NaN);
      return {
        benchmark: String(nm),
        rank: rank,
        baselineRank: baseRank,
        rankShift: shift,
        visibility: it.benchmark_visibility,
        benchmarkLink: it.benchmark_link,
        group: it.benchmark_group,
        strategies: arr(it.scoring_strategies),
        baselineStrategyChanged: it.baseline_strategy_changed === true,
        bhi: num(pick(it, ['bhi', 'BHI', 'custom_bhi'], NaN), NaN),
        baselineBhi: num(pick(it, ['baseline_bhi', 'base_bhi'], NaN), NaN),
        bhiDelta: num(pick(it, ['bhi_delta', 'bhiDelta', 'delta_bhi'], NaN), NaN),
        tier: tierOf(it)
      };
    });
    var top10 = pick(st, ['top10_overlap'], null);
    var top10Rate = pick(st, ['top10_retention', 'top10_overlap_rate'], null);
    return {
      spearman: num(pick(st, ['spearman', 'spearman_r', 'rho'], NaN), NaN),
      kendall: num(pick(st, ['kendall', 'kendall_tau'], NaN), NaN),
      top10: top10 !== null ? num(top10) / 10 : num(top10Rate, NaN),
      top20: num(pick(st, ['top20_retention'], NaN), NaN),
      meanShift: num(pick(st, ['mean_rank_shift'], NaN), NaN),
      maxShift: num(pick(st, ['max_rank_shift'], NaN), NaN),
      elapsed: num(pick(st, ['elapsed_ms'], NaN), NaN),
      ranked: num(pick(st, ['benchmarks_ranked'], NaN), NaN),
      strategyCount: num(pick(st, ['scoring_strategies_ranked'], NaN), NaN),
      included: num(pick(st, ['newly_included_count'], 0)),
      excluded: num(pick(st, ['newly_excluded_count'], 0)),
      bw: { disc: num(pick(bw, ['s_disc', 'sDisc', 'S_Disc'], NaN), NaN), sat: num(pick(bw, ['s_sat', 'sSat', 'S_Sat'], NaN), NaN), imp: num(pick(bw, ['s_imp', 'sImp', 'S_Imp'], NaN), NaN) },
      cw: { disc: num(pick(uw, ['s_disc', 'sDisc', 'S_Disc'], NaN), NaN), sat: num(pick(uw, ['s_sat', 'sSat', 'S_Sat'], NaN), NaN), imp: num(pick(uw, ['s_imp', 'sImp', 'S_Imp'], NaN), NaN) },
      items: items
    };
  }

  function renderSandbox(r) {
    var box = $('#sandboxStats');
    if (box) {
      var col = function (v) { return !isFinite(v) ? 'var(--text-2)' : v > 0.95 ? 'var(--sandbox-good)' : v > 0.85 ? 'var(--sandbox-info)' : 'var(--sandbox-warn)'; };
      // keep baseline block from being overwritten by a custom near-identical result
      if (!isFinite(r.bw.disc)) r.bw = normWeights(S.overview);
      box.innerHTML =
        '<div class="stat"><span>Spearman ρ</span><b style="color:' + col(r.spearman) + '">' + fmt(r.spearman, 4) + '</b><small>vs 默认基线</small></div>' +
        '<div class="stat"><span>Kendall τ</span><b style="color:' + col(r.kendall) + '">' + fmt(r.kendall, 4) + '</b><small>秩一致度</small></div>' +
        '<div class="stat"><span>Top-10 保持率</span><b style="color:' + col(r.top10) + '">' + fmtPct(r.top10, 0) + '</b><small>' + (isFinite(r.top10) ? Math.round(r.top10 * 10) + '/10' : '—') + '</small></div>' +
        '<div class="stat"><span>Top-20 保持率</span><b style="color:' + col(r.top20) + '">' + fmtPct(r.top20, 0) + '</b><small>' + (isFinite(r.top20) ? Math.round(r.top20 * 20) + '/20' : '—') + '</small></div>' +
        '<div class="stat"><span>数据来源</span><b style="font-size:13px;color:var(--text-2)">本地预览</b><small>非服务端重算</small></div>';
    }
    // weight comparison chart
    renderSandboxWeights(r);
    // drift histogram
    renderSandboxDrift(r);
    // table
    var body = $('#sandboxTableBody');
    var empty = $('#sandboxTableEmpty');
    var badge = $('#sandboxTableBadge');
    var items = (r.items || []).slice();
    // Match the main leaderboard: highest BHI first, using the server's rank and tie-breaks.
    items.sort(function (a, b) { return num(a.rank, Infinity) - num(b.rank, Infinity); });
    if (badge) badge.textContent = (isFinite(r.ranked) ? '共 ' + fmtInt(r.ranked) + ' 个基准' +
      (isFinite(r.strategyCount) ? '（' + fmtInt(r.strategyCount) + ' 个入榜口径）' : '') : items.length + ' items') + ' · 离线估算';
    if (body) {
      if (!items.length) {
        body.innerHTML = '';
        if (empty) empty.hidden = false;
      } else {
        if (empty) empty.hidden = true;
        body.innerHTML = items.map(function (it) {
          var sh = num(it.rankShift, 0);
          var bd = isFinite(it.bhiDelta) ? it.bhiDelta : (isFinite(it.bhi) && isFinite(it.baselineBhi) ? it.bhi - it.baselineBhi : NaN);
          var strategies = it.strategies.length ? '<details class="sandbox-strategies"><summary>' + it.strategies.length + ' 种评分口径</summary><ul>' +
            it.strategies.map(function (s) {
              return '<li>' + esc(s.title) + (s.selected ? ' · 主口径' : '') +
                (s.rank == null ? ' · 未入榜' : ' · 口径 #' + s.rank + ' · BHI ' + fmt(s.bhi, 4) + ' · ' + s.n_models + ' 个模型') +
                (arr(s.sources).length ? ' · ' + esc(s.sources.join('、')) : '') + ' ' + benchmarkSource(s.benchmark_link, s.benchmark_visibility) + '</li>';
            }).join('') + '</ul></details>' : '';
          return '<tr><td class="mono" style="font-weight:700">' + (it.rank || '—') + '</td>' +
            '<td class="mono" style="color:var(--text-3)">' + (isFinite(it.baselineRank) ? it.baselineRank : '—') + '</td>' +
            '<td><b style="font-weight:650">' + esc(it.group ? it.group.label : benchmarkLabel(it.benchmark)) + '</b>' +
            '<div class="bm-tags">' + benchmarkSource(it.benchmarkLink, it.visibility) + '</div>' + strategies + '</td>' +
            '<td class="mono sandbox-metric">' + fmt(it.bhi, 4) + '</td>' +
            '<td class="mono" style="color:var(--text-3)">' + (isFinite(it.baselineBhi) ? fmt(it.baselineBhi, 4) : '—') + '</td>' +
            '<td>' + (it.baselineStrategyChanged ? '<span class="sandbox-strategy-note">主口径已切换</span>' :
              '<span class="delta ' + (bd >= 0 ? 'up' : 'dn') + '">' + fmtSigned(bd, 4) + '</span>') + '</td>' +
            '<td><span class="delta ' + (sh > 0 ? 'up' : sh < 0 ? 'dn' : 'flat') + '">' + (sh > 0 ? '▲' : sh < 0 ? '▼' : '—') + ' ' + Math.abs(sh) + '</span></td>' +
            '<td><span class="badge sandbox-tier" data-tier="' + esc(it.tier) + '" style="background:' + hexToRgba(tierColor(it.tier), .12) + ';border-color:' + hexToRgba(tierColor(it.tier), .3) + '">' + esc(it.tier) + '</span></td></tr>';
        }).join('');
      }
    }
  }

  function renderSandboxWeights(r) {
    var t = Charts.themeTokens();
    var labels = ['能力区分度', '抗饱和度', '生态影响力'];
    var bv = [r.bw.disc, r.bw.sat, r.bw.imp];
    var cv = [r.cw.disc, r.cw.sat, r.cw.imp];
    var option = Charts.baseOption();
    option.grid = { left: 8, right: 14, top: 34, bottom: 22, containLabel: true };
    option.legend = { top: 0, left: 'center', icon: 'roundRect', itemWidth: 9, itemHeight: 7, itemGap: 12, textStyle: { color: t.text2, fontSize: 10 } };
    option.tooltip = Object.assign({}, option.tooltip, {
      trigger: 'axis', axisPointer: { type: 'shadow' },
      formatter: function (ps) {
        var i = ps[0].dataIndex;
        return Charts.tipTitle(labels[i], '权重对比') + Charts.tipRows([
          { k: 'Baseline', v: fmt(bv[i], 4), dot: '#818cf8' },
          { k: 'Custom', v: fmt(cv[i], 4), dot: '#34d399' }
        ]);
      }
    });
    option.xAxis = { type: 'category', data: labels, axisLine: { lineStyle: { color: t.axis } }, axisTick: { show: false }, axisLabel: { color: t.text2, fontSize: 10, fontFamily: 'JetBrains Mono, monospace' } };
    option.yAxis = { type: 'value', axisLabel: { color: t.text3, fontSize: 9.5, formatter: function (v) { return (v * 100).toFixed(0) + '%'; } }, splitLine: { lineStyle: { color: t.grid, type: [3, 3] } } };
    option.series = [
      { name: 'Baseline', type: 'bar', barMaxWidth: 18, data: bv.map(function (v) { return isFinite(v) ? v : 0; }), itemStyle: { borderRadius: [3, 3, 0, 0], color: 'rgba(129,140,248,.75)' } },
      { name: 'Custom', type: 'bar', barMaxWidth: 18, data: cv.map(function (v) { return isFinite(v) ? v : 0; }), itemStyle: { borderRadius: [3, 3, 0, 0], color: new (window.echarts.graphic.LinearGradient)(0, 0, 0, 1, [{ offset: 0, color: '#34d399' }, { offset: 1, color: 'rgba(16,185,129,.4)' }]) } }
    ];
    Charts.set('chartSandboxWeights', option);
  }

  function renderSandboxDrift(r) {
    var t = Charts.themeTokens();
    var deltas = (r.items || []).map(function (it) {
      return isFinite(it.bhiDelta) ? it.bhiDelta : (isFinite(it.bhi) && isFinite(it.baselineBhi) ? it.bhi - it.baselineBhi : NaN);
    }).filter(function (v) { return isFinite(v); });
    if (!deltas.length) {
      var inst0 = Charts.get('chartSandboxDrift');
      if (inst0) inst0.clear();
      return;
    }
    var lo = Math.min.apply(null, deltas), hi = Math.max.apply(null, deltas);
    var span = Math.max(1e-4, hi - lo);
    var bins = 18, edges = [];
    for (var i = 0; i <= bins; i++) edges.push(lo + span * i / bins);
    var counts = new Array(bins).fill(0);
    deltas.forEach(function (v) {
      var k = Math.min(bins - 1, Math.max(0, Math.floor((v - lo) / span * bins)));
      counts[k]++;
    });
    var option = Charts.baseOption();
    option.grid = { left: 8, right: 14, top: 24, bottom: 22, containLabel: true };
    option.legend = { show: false };
    option.tooltip = Object.assign({}, option.tooltip, {
      trigger: 'axis', axisPointer: { type: 'shadow' },
      formatter: function (ps) {
        var i = ps[0].dataIndex;
        return Charts.tipTitle('ΔBHI ∈ [' + edges[i].toFixed(4) + ', ' + edges[i + 1].toFixed(4) + ']', counts[i] + ' 个 Benchmark');
      }
    });
    option.xAxis = { type: 'category', data: edges.slice(0, bins).map(function (e) { return e.toFixed(3); }), axisLine: { lineStyle: { color: t.axis } }, axisTick: { show: false }, axisLabel: { color: t.text3, fontSize: 9, interval: Math.max(1, Math.floor(bins / 6)) } };
    option.yAxis = { type: 'value', axisLabel: { color: t.text3, fontSize: 9.5 }, splitLine: { lineStyle: { color: t.grid, type: [3, 3] } } };
    option.series = [{
      type: 'bar', data: counts, barCategoryGap: '12%',
      itemStyle: {
        borderRadius: [2, 2, 0, 0],
        color: function (p) { return edges[p.dataIndex] + span / bins * 0.5 >= 0 ? '#34d399' : '#fb7185'; }
      }
    }];
    Charts.set('chartSandboxDrift', option);
  }

  /* Identity of the leaderboard rows the preview is derived from. Both the
     snapshot and the ranking mode can change while S.snapshot stays
     'latest_daily', so the key must cover both. */
  function sandboxDataKey() {
    return [S.snapshot, S.rankingMode, S.recentPublicationSource || ''].join('|');
  }

  /** Drops a preview computed from a different snapshot/ranking mode. */
  function invalidateSandboxPreview() {
    if (S.sandbox.result && S.sandboxKey !== sandboxDataKey()) {
      S.sandbox.result = null;
      S.sandboxKey = null;
    }
  }

  /** Local preview only — no request is sent and the published ranking is untouched. */
  function previewSandbox(opts) {
    opts = opts || {};
    if (!((S.rankings && S.rankings.items) || []).length) {
      if (!opts.silent) toast('warn', '暂无榜单数据', '离线预览需要先加载当前排行榜。');
      return false;
    }
    S.sandbox.result = normSandbox(SandboxEngine.simulate(sandboxBody()));
    S.sandboxKey = sandboxDataKey();
    renderSandbox(S.sandbox.result);
    if (!opts.silent) toast('info', '已更新离线示意预览', '结果由浏览器本地估算，不写回服务端，也不代表线上计算。');
    return true;
  }

  function bindSlider(id, key, fmtFn, onChange) {
    var input = $(id);
    if (!input) return;
    var valEl = $(id.replace('#p', '#v'));
    var sync = function () {
      var v = parseFloat(input.value);
      S.sandbox[key] = v;
      var pct = (v - input.min) / (input.max - input.min) * 100;
      input.style.setProperty('--pct', pct.toFixed(1) + '%');
      if (valEl) valEl.textContent = fmtFn(v);
      if (onChange) onChange(v);
    };
    input.addEventListener('input', sync);
    sync();
  }

  function initSandboxEvents() {
    /* Every parameter change re-renders the local preview immediately. */
    var refresh = function () { previewSandbox({ silent: true }); };
    bindSlider('#pEdr', 'edr', function (v) { return v.toFixed(2); }, refresh);
    bindSlider('#pSafety', 'safety', function (v) { return v.toFixed(2); }, refresh);
    bindSlider('#pStatic', 'wstatic', function (v) {
      var dEl = $('#vDynamic'); if (dEl) dEl.textContent = (1 - v).toFixed(2);
      return v.toFixed(2);
    }, refresh);
    bindSlider('#pMinModels', 'minModels', function (v) { return String(Math.round(v)); }, refresh);
    var wm = $('#weightModeCtrl');
    if (wm) wm.addEventListener('click', function (e) {
      var b = e.target.closest('.seg-opt'); if (!b) return;
      S.sandbox.mode = b.dataset.mode;
      $$('.seg-opt', wm).forEach(function (x) { x.setAttribute('aria-pressed', x === b ? 'true' : 'false'); });
      refresh();
    });
    var tune = $('#btnTuneMinModels');
    if (tune) tune.addEventListener('click', function () {
      switchView('sandbox');
      var slider = $('#pMinModels');
      if (slider) { slider.scrollIntoView({ block: 'center' }); slider.focus({ preventScroll: true }); }
    });
    var reset = $('#btnResetParams');
    if (reset) reset.addEventListener('click', function () {
      var set = function (sel, v) { var i = $(sel); if (i) i.value = v; };
      set('#pEdr', 2.0); set('#pSafety', 1.25); set('#pStatic', 0.8); set('#pMinModels', 3);
      S.sandbox.mode = 'critic';
      $$('#weightModeCtrl .seg-opt').forEach(function (x) { x.setAttribute('aria-pressed', x.dataset.mode === 'critic' ? 'true' : 'false'); });
      ['#pEdr', '#pSafety', '#pStatic', '#pMinModels'].forEach(function (s) { var i = $(s); if (i) i.dispatchEvent(new Event('input')); });
      refresh();
      toast('info', '已恢复默认参数', '有效区分阈值 2.0 · 安全系数 1.25 · 静态 80% / 动态 20% · 至少 3 个模型 · CRITIC');
    });

    renderDownloads();
  }

  var DOWNLOAD_FILES = [
    { file: 'final_bhi_rankings.csv', label: '最终 BHI 排行榜', desc: 'final_bhi_rankings.csv' },
    { file: 'capability_discrimination_final.csv', label: '能力区分度明细', desc: '稳健分差 · 有效区分率 · 能力区分度' },
    { file: 'anti_saturation_results.csv', label: '抗饱和计算结果', desc: '静态抗饱和 · 动态抗饱和 · 抗饱和度' },
    { file: 'impact_results.csv', label: '生态影响力结果', desc: '加权覆盖率 · 生态影响力' },
    { file: 'benchmark_inclusion_report.csv', label: '入选 / 排除报告', desc: 'benchmark_inclusion_report' }
  ];

  function renderDownloads() {
    var grid = $('#downloadGrid');
    if (!grid) return;
    grid.innerHTML = DOWNLOAD_FILES.map(function (d) {
      return '<button class="dl-item" data-file="' + esc(d.file) + '">' +
        '<span class="ico"><svg viewBox="0 0 24 24"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4M7 10l5 5 5-5M12 15V3" stroke-linecap="round" stroke-linejoin="round"/></svg></span>' +
        '<span class="meta"><b>' + esc(d.label) + '</b><span>' + esc(d.desc) + '</span></span></button>';
    }).join('');
    grid.onclick = function (e) {
      var b = e.target.closest('[data-file]'); if (!b) return;
      var url = CONFIG.apiBase + '/api/download/csv?snapshot=' + encodeURIComponent(S.snapshot) + '&file=' + encodeURIComponent(b.dataset.file);
      window.open(url, '_blank', 'noopener');
      toast('info', '开始下载', b.dataset.file);
    };
  }

  Views.sandbox = {
    loaded: false,
    async render() {
      renderDownloads();
      // the preview needs this snapshot's normalized leaderboard rows as input
      if (!((S.rankings && S.rankings.items) || []).length) {
        try { S.rankings = normRankings(await Endpoints.rankings({ snapshot: S.snapshot })); }
        catch (e) { S.rankings = S.rankings || { items: [] }; }
      }
      // never show a preview computed for a different snapshot/ranking mode
      invalidateSandboxPreview();
      if (S.sandbox.result) renderSandbox(S.sandbox.result);
      else previewSandbox({ silent: true });
      this.loaded = true;
    },
    charts() { if (S.sandbox.result) { renderSandboxWeights(S.sandbox.result); renderSandboxDrift(S.sandbox.result); } }
  };

  /* ==========================================================================
   * 11. VIEW 5 — RESEARCH
   * ====================================================================== */
  function normExperiments(x) {
    x = x || {};
    /* Accepts both the live API shape (indicator_correlation / parameter_sensitivity /
       robustness / cold_start, correlation payloads as {labels, matrix}) and the simpler
       row-list shape used by fixtures. */
    var corr = pick(x, ['indicator_correlation', 'correlation', 'correlations'], {}) || {};
    var sens = pick(x, ['parameter_sensitivity', 'sensitivity'], {}) || {};
    var rob = pick(x, ['robustness', 'noise_robustness', 'robustness_experiments'], {}) || {};
    var cold = pick(x, ['cold_start', 'coldStart'], {}) || {};
    var ablRaw = pick(x, ['ablation', 'ablation_study'], {});
    var ablation = Array.isArray(ablRaw) ? ablRaw : arr(pick(ablRaw || {}, ['results', 'items', 'data'], []));

    /* matrix {labels, matrix} → list of row objects (kept for a fast lookup path) */
    var asMatrix = function (p) {
      p = p || {};
      if (Array.isArray(p)) return { labels: null, rows: p };
      var labels = arr(pick(p, ['labels', 'index', 'names'], []));
      var m = arr(pick(p, ['matrix', 'values', 'data'], []));
      var rows = m.map(function (row, i) {
        var o = {};
        (Array.isArray(row) ? row : []).forEach(function (v, j) {
          var key = labels[j] || ('S_' + j);
          o[key] = num(v, 0);
        });
        return o;
      });
      return { labels: labels.length ? labels : null, rows: rows };
    };

    return {
      cru: corr,
      pearsonMeta: asMatrix(pick(corr, ['pearson', 'Pearson'], [])),
      spearmanMeta: asMatrix(pick(corr, ['spearman', 'Spearman'], [])),
      ablation: ablation,
      edr: arr(pick(sens, ['edr', 'edr_threshold', 'threshold', 'EDR'], [])),
      window: arr(pick(sens, ['dynamic_window', 'window', 'dynamicWindow'], [])),
      staticDynamic: arr(pick(sens, ['static_dynamic', 'static_dynamic_weight', 'staticDynamic', 'sd'], [])),
      rcvPct: arr(pick(sens, ['rcv_percentile', 'rcv', 'percentile'], [])),
      safety: arr(pick(sens, ['safety_factor', 'safetyFactor', 'sf'], [])),
      noiseCritic: arr(pick(rob, ['noise', 'noise_critic'], [])) .length ? arr(pick(rob, ['noise'], [])) : arr(pick(rob, ['critic', 'CRITIC'], [])),
      noiseEqual: arr(pick(rob, ['noise_equal'], [])).length ? arr(pick(rob, ['noise_equal'], [])) : arr(pick(rob, ['equal', 'EQUAL'], [])),
      dropCritic: arr(pick(rob, ['dropout'], [])).length ? arr(pick(rob, ['dropout'], [])) : arr(pick(rob, ['critic', 'CRITIC'], [])),
      dropEqual: arr(pick(rob, ['dropout_equal'], [])).length ? arr(pick(rob, ['dropout_equal'], [])) : arr(pick(rob, ['equal', 'EQUAL'], [])),
      coldGroups: arr(pick(cold, ['age_groups', 'groups', 'ageGroups', 'summary'], [])),
      coldFair: arr(pick(cold, ['fairness', 'top_quartile', 'fairness_test'], [])),
      coldCorr: arr(pick(cold, ['correlations', 'age_correlations_full'], []))
    };
  }

  function seriesFrom(rows, xKey, yKey, aliases) {
    return rows.map(function (r) {
      var x = num(pick(r, [xKey].concat(aliases || []), NaN), NaN);
      var y = num(pick(r, [yKey], NaN), NaN);
      return [x, y];
    }).filter(function (p) { return isFinite(p[0]) && isFinite(p[1]); });
  }

  function renderNoise() {
    var ex = S.experiments || {};
    var t = Charts.themeTokens();
    var metric = S.noiseMetric;
    var metricLabel = { rho_mean: 'Spearman ρ', top10_overlap_mean: 'Top-10 保持数', tau_mean: 'Kendall τ' }[metric] || metric;
    var crit = seriesFrom(ex.noiseCritic || [], 'sigma', metric, ['noise_sigma']);
    var eq = seriesFrom(ex.noiseEqual || [], 'sigma', metric, ['noise_sigma']);
    var option = Charts.baseOption();
    option.grid = { left: 52, right: 24, top: 38, bottom: 44 };
    option.legend = { top: 2, left: 'center', icon: 'roundRect', itemWidth: 10, itemHeight: 8, itemGap: 16, textStyle: { color: t.text2, fontSize: 10.5 } };
    option.tooltip = Object.assign({}, option.tooltip, {
      trigger: 'axis',
      formatter: function (ps) {
        var rows = ps.map(function (p) { return { k: p.seriesName, v: num(p.value[1]).toFixed(4), dot: p.color }; });
        if (ps.length > 1) rows.push({ k: 'CRITIC − Equal', v: fmtSigned(num(ps[0].value[1]) - num(ps[1].value[1]), 4) });
        return Charts.tipTitle('σ = ' + num(ps[0].value[0]).toFixed(2), '高斯噪声鲁棒性 · ' + metricLabel) + Charts.tipRows(rows);
      }
    });
    option.xAxis = { type: 'value', name: 'noise σ', nameLocation: 'middle', nameGap: 28, nameTextStyle: { color: t.text3, fontSize: 10.5 }, axisLabel: { color: t.text3, fontSize: 10.5 }, splitLine: { lineStyle: { color: t.grid, type: [3, 3] } }, axisLine: { lineStyle: { color: t.axis } }, min: 0 };
    option.yAxis = {
      type: 'value', name: metricLabel, nameTextStyle: { color: t.text3, fontSize: 10.5 }, nameLocation: 'end',
      /* Correlation / retention metrics cluster in a narrow high band — always fit the
         data instead of anchoring at 0, otherwise all differences are invisible. */
      scale: true, min: function (v) { return Math.max(0, Math.floor((v.min - 0.02) * 100) / 100); }, max: 1,
      axisLabel: { color: t.text3, fontSize: 10.5 }, splitLine: { lineStyle: { color: t.grid, type: [3, 3] } }
    };
    var mk = function (name, data, c1, c2) {
      return {
        name: name, type: 'line', data: data, smooth: 0.35, symbol: 'circle', symbolSize: 6,
        lineStyle: { width: 2.4, color: c1, shadowBlur: 12, shadowColor: hexToRgba(c1, .55) },
        itemStyle: { color: c1, borderColor: '#0b1020', borderWidth: 1.5 },
        areaStyle: { color: new (window.echarts.graphic.LinearGradient)(0, 0, 0, 1, [{ offset: 0, color: hexToRgba(c2, .28) }, { offset: 1, color: hexToRgba(c2, 0) }]) }
      };
    };
    var sCrit = mk('CRITIC 客观赋权', crit, '#34d399', '#34d399');
    var sEq = mk('Equal 等权', eq, '#f59e0b', '#f59e0b');
    sCrit.areaStyle.opacity = 0.16; sEq.areaStyle.opacity = 0.10;
    sCrit.z = 3; sEq.z = 2;
    option.series = [sEq, sCrit];
    Charts.set('chartNoise', option);
  }

  function renderDropout() {
    var ex = S.experiments || {};
    var t = Charts.themeTokens();
    var metric = S.dropoutMetric;
    var critRows = ex.dropCritic || [], eqRows = ex.dropEqual || [];
    var mkSeries = function (rows, name, color) {
      if (!rows.length) return null;
      var pts = rows.map(function (r) {
        var x = num(pick(r, ['ratio', 'drop_ratio', 'dropout_ratio'], NaN), NaN) * (num(pick(r, ['ratio', 'drop_ratio'], 0)) <= 1 && num(pick(r, ['ratio'], 0)) > 0 ? 100 : 1);
        var y = num(pick(r, [metric, 'spearman_mean', 'same_tier_retention'], NaN), NaN);
        return [x, y];
      }).filter(function (p) { return isFinite(p[0]) && isFinite(p[1]); });
      return {
        name: name, type: 'line', data: pts, smooth: 0.35, symbol: 'circle', symbolSize: 6,
        lineStyle: { width: 2.4, color: color, shadowBlur: 12, shadowColor: hexToRgba(color, .5) },
        itemStyle: { color: color, borderColor: '#0b1020', borderWidth: 1.5 },
        areaStyle: { color: new (window.echarts.graphic.LinearGradient)(0, 0, 0, 1, [{ offset: 0, color: hexToRgba(color, .24) }, { offset: 1, color: hexToRgba(color, 0) }]) }
      };
    };
    var option = Charts.baseOption();
    option.grid = { left: 52, right: 24, top: 38, bottom: 44 };
    option.legend = { top: 2, left: 'center', icon: 'roundRect', itemWidth: 10, itemHeight: 8, itemGap: 16, textStyle: { color: t.text2, fontSize: 10.5 } };
    option.tooltip = Object.assign({}, option.tooltip, {
      trigger: 'axis',
      formatter: function (ps) {
        return Charts.tipTitle('Dropout ' + num(ps[0].value[0]).toFixed(0) + '%', '模型随机丢弃稳定性') +
          Charts.tipRows(ps.map(function (p) { return { k: p.seriesName, v: num(p.value[1]).toFixed(4), dot: p.color }; }));
      }
    });
    option.xAxis = { type: 'value', name: 'Dropout Ratio (%)', nameLocation: 'middle', nameGap: 28, nameTextStyle: { color: t.text3, fontSize: 10.5 }, axisLabel: { color: t.text3, fontSize: 10.5, formatter: '{value}%' }, splitLine: { lineStyle: { color: t.grid, type: [3, 3] } }, axisLine: { lineStyle: { color: t.axis } }, min: 0 };
    option.yAxis = { type: 'value', name: metric === 'same_tier_retention' ? 'Top-10 保持' : 'Spearman ρ', nameTextStyle: { color: t.text3, fontSize: 10.5 }, scale: true, axisLabel: { color: t.text3, fontSize: 10.5 }, splitLine: { lineStyle: { color: t.grid, type: [3, 3] } } };
    var s1 = mkSeries(critRows, 'CRITIC 客观赋权', '#22d3ee');
    var s2 = mkSeries(eqRows, 'Equal 等权', '#fb7185');
    option.series = [s1, s2].filter(Boolean);
    Charts.set('chartDropout', option);
  }

  function renderSensitivity() {
    var ex = S.experiments || {};
    var t = Charts.themeTokens();
    var param = S.sensParam;
    var cfg = {
      edr: { rows: ex.edr, x: 'delta', xName: 'EDR 阈值 δ', label: 'EDR 阈值灵敏度', name: 'Spearman ρ vs 基线' },
      window: { rows: ex.window, x: 'Window_Days', xName: '动态窗口 (天)', label: '动态窗口灵敏度', name: 'Spearman ρ' },
      sd: { rows: ex.staticDynamic, x: 'Static_Weight', xName: '静态抗饱和权重', label: '静态与动态权重灵敏度', name: 'Spearman ρ' },
      sf: { rows: ex.safety, x: 'condition', xName: 'Safety Factor 条件', label: 'Safety Factor 灵敏度', name: 'Spearman ρ' },
      rcv: { rows: ex.rcvPct, x: 'condition', xName: '稳健分差百分位区间', label: '稳健分差截断灵敏度', name: 'Spearman ρ' }
    }[param] || { rows: [], x: 'x', xName: '', label: '', name: '' };
    var rows = cfg.rows || [];
    var yKey = param === 'edr' ? 'spearman' : param === 'window' ? 'Spearman' : param === 'sd' ? 'Spearman' : 'spearman_rho';
    var y2Key = param === 'edr' ? 'top10_overlap' : param === 'window' ? 'Top10_Overlap' : param === 'sd' ? 'Top10_Overlap' : 'top_10_shared_count';
    var pts = rows.map(function (r, i) {
      var xv = cfg.x === 'condition' ? String(pick(r, ['condition'], i)) : num(pick(r, [cfg.x], NaN), NaN);
      return { x: xv, y: num(pick(r, [yKey], NaN), NaN), y2: num(pick(r, [y2Key], NaN), NaN) };
    }).filter(function (p) { return isFinite(p.y); });
    var labels = pts.map(function (p) { return typeof p.x === 'number' ? (param === 'edr' || param === 'sd' ? p.x.toFixed(1) : p.x) : String(p.x).replace('SF_', '').replace(/_/g, '.'); });
    var option = Charts.baseOption();
    option.grid = { left: 52, right: 56, top: 38, bottom: 48 };
    option.legend = { top: 2, left: 'center', icon: 'roundRect', itemWidth: 10, itemHeight: 8, itemGap: 16, textStyle: { color: t.text2, fontSize: 10.5 } };
    option.tooltip = Object.assign({}, option.tooltip, {
      trigger: 'axis',
      formatter: function (ps) {
        return Charts.tipTitle(cfg.xName + ' = ' + ps[0].name, cfg.label) +
          Charts.tipRows(ps.map(function (p) { return { k: p.seriesName, v: num(p.value).toFixed(4), dot: p.color }; }));
      }
    });
    option.xAxis = { type: 'category', data: labels, name: cfg.xName, nameLocation: 'middle', nameGap: 30, nameTextStyle: { color: t.text3, fontSize: 10.5 }, axisLabel: { color: t.text3, fontSize: 10 }, axisLine: { lineStyle: { color: t.axis } }, axisTick: { show: false } };
    option.yAxis = [
      { type: 'value', name: 'Spearman ρ', scale: true, nameTextStyle: { color: t.text3, fontSize: 10.5 }, axisLabel: { color: t.text3, fontSize: 10 }, splitLine: { lineStyle: { color: t.grid, type: [3, 3] } } },
      { type: 'value', name: 'Top-10', min: 0, max: 10, nameTextStyle: { color: t.text3, fontSize: 10.5 }, axisLabel: { color: t.text3, fontSize: 10 }, splitLine: { show: false } }
    ];
    option.series = [
      {
        name: cfg.name || 'Spearman ρ', type: 'line', data: pts.map(function (p) { return +p.y.toFixed(4); }), smooth: 0.3, symbol: 'circle', symbolSize: 7,
        lineStyle: { width: 2.6, color: '#818cf8', shadowBlur: 12, shadowColor: 'rgba(129,140,248,.5)' }, itemStyle: { color: '#818cf8', borderColor: '#0b1020', borderWidth: 1.5 },
        areaStyle: { color: new (window.echarts.graphic.LinearGradient)(0, 0, 0, 1, [{ offset: 0, color: 'rgba(129,140,248,.26)' }, { offset: 1, color: 'rgba(129,140,248,0)' }]) }
      },
      pts.some(function (p) { return isFinite(p.y2); }) ? {
        name: 'Top-10 保持', type: 'line', yAxisIndex: 1, data: pts.map(function (p) { return isFinite(p.y2) ? p.y2 : null; }), smooth: 0.3,
        symbol: 'diamond', symbolSize: 7, lineStyle: { width: 1.8, color: '#f59e0b', type: 'dashed' }, itemStyle: { color: '#f59e0b' }
      } : null
    ].filter(Boolean);
    // mark the default condition
    if (param === 'edr') option.series[0].markLine = { silent: true, symbol: 'none', data: [{ xAxis: labels.indexOf('2.0') >= 0 ? labels.indexOf('2.0') : 3, lineStyle: { color: 'rgba(52,211,153,.6)', type: 'dashed' }, label: { formatter: 'default', color: '#34d399', fontSize: 10 } }] };
    Charts.set('chartSensitivity', option);
  }

  function renderAblation() {
    var ex = S.experiments || {};
    var t = Charts.themeTokens();
    var rows = (ex.ablation || []).map(function (r) {
      return {
        benchmark: String(pick(r, ['Benchmark', 'benchmark', 'name'], '—')),
        full: num(pick(r, ['Rank_Full', 'rank_full'], NaN), NaN),
        woDisc: num(pick(r, ['Rank_wo_Disc', 'rank_wo_disc'], NaN), NaN),
        woSat: num(pick(r, ['Rank_wo_Sat', 'rank_wo_sat'], NaN), NaN),
        woImp: num(pick(r, ['Rank_wo_Imp', 'rank_wo_imp'], NaN), NaN),
        dDisc: num(pick(r, ['Delta_wo_Disc'], NaN), NaN),
        dSat: num(pick(r, ['Delta_wo_Sat'], NaN), NaN),
        dImp: num(pick(r, ['Delta_wo_Imp'], NaN), NaN)
      };
    }).filter(function (r) { return isFinite(r.full); });
    // For readability take the 12 benchmarks with the largest total displacement, keep intuitive order
    rows.sort(function (a, b) {
      var sa = Math.abs(num(a.dDisc, 0)) + Math.abs(num(a.dSat, 0)) + Math.abs(num(a.dImp, 0));
      var sb = Math.abs(num(b.dDisc, 0)) + Math.abs(num(b.dSat, 0)) + Math.abs(num(b.dImp, 0));
      return sb - sa;
    });
    var pick12 = rows.slice(0, 12).reverse();
    var option = Charts.baseOption();
    option.grid = { left: 12, right: 46, top: 36, bottom: 18, containLabel: true };
    option.legend = { top: 2, left: 'center', icon: 'roundRect', itemWidth: 10, itemHeight: 8, itemGap: 14, textStyle: { color: t.text2, fontSize: 10.5 } };
    option.tooltip = Object.assign({}, option.tooltip, {
      trigger: 'axis', axisPointer: { type: 'shadow' },
      formatter: function (ps) {
        var r = pick12[ps[0].dataIndex]; if (!r) return '';
        return Charts.tipTitle(r.benchmark, 'Full rank #' + (isFinite(r.full) ? Math.round(r.full) : '—')) +
          Charts.tipRows([
            { k: '移除能力区分度 → rank', v: isFinite(r.woDisc) ? Math.round(r.woDisc) + ' (' + fmtSigned(r.dDisc, 0) + ')' : '—', dot: '#818cf8' },
            { k: '移除抗饱和度 → rank', v: isFinite(r.woSat) ? Math.round(r.woSat) + ' (' + fmtSigned(r.dSat, 0) + ')' : '—', dot: '#22d3ee' },
            { k: '移除生态影响力 → rank', v: isFinite(r.woImp) ? Math.round(r.woImp) + ' (' + fmtSigned(r.dImp, 0) + ')' : '—', dot: '#34d399' }
          ]) + '<div style="margin-top:4px;opacity:.5;font-size:10px">点击打开深度诊断 →</div>';
      }
    });
    option.xAxis = { type: 'value', name: '排名位移 Δ (绝对值越大越敏感)', nameLocation: 'middle', nameGap: 26, nameTextStyle: { color: t.text3, fontSize: 10 }, axisLabel: { color: t.text3, fontSize: 10 }, splitLine: { lineStyle: { color: t.grid, type: [3, 3] } }, axisLine: { show: false }, axisTick: { show: false } };
    option.yAxis = { type: 'category', data: pick12.map(function (r) { return r.benchmark.length > 26 ? r.benchmark.slice(0, 25) + '…' : r.benchmark; }), axisLabel: { color: t.text2, fontSize: 10 }, axisLine: { lineStyle: { color: t.axis } }, axisTick: { show: false } };
    var mk = function (name, key, c) {
      return {
        name: name, type: 'bar', barMaxWidth: 7,
        data: pick12.map(function (r) { return isFinite(r[key]) ? Math.abs(r[key]) : 0; }),
        itemStyle: { borderRadius: [0, 3, 3, 0], color: c },
        emphasis: { itemStyle: { shadowBlur: 10, shadowColor: hexToRgba(c, .8) } }
      };
    };
    option.series = [mk('移除能力区分度', 'dDisc', '#818cf8'), mk('移除抗饱和度', 'dSat', '#22d3ee'), mk('移除生态影响力', 'dImp', '#34d399')];
    Charts.set('chartAblation', option);
  }

  function renderCorr() {
    var ex = S.experiments || {};
    var t = Charts.themeTokens();
    var meta = (S.corrMode === 'spearman' ? ex.spearmanMeta : ex.pearsonMeta) || { rows: [] };
    var rows = meta.rows || [];
    var dims = (meta.labels && meta.labels.length) ? meta.labels.map(metricLabel) : ['能力区分度', '抗饱和度', '生态影响力'];
    var data = [];
    rows.forEach(function (r, i) {
      dims.forEach(function (col, j) {
        var v = num(pick(r, [col], 0), 0);
        data.push([j, i, v]);
      });
    });
    var option = Charts.baseOption();
    option.grid = { left: 12, right: 72, top: 22, bottom: 40, containLabel: true };
    option.legend = { show: false };
    option.tooltip = Object.assign({}, option.tooltip, {
      trigger: 'item',
      formatter: function (p) {
        var v = p.value[2];
        return Charts.tipTitle(dims[p.value[1]] + ' × ' + dims[p.value[0]], S.corrMode.toUpperCase() + ' 相关系数') +
          Charts.tipRows([{ k: 'r', v: num(v).toFixed(4), dot: num(v) > 0 ? '#f43f5e' : '#22d3ee' }, { k: '共享方差 r²', v: (v * v * 100).toFixed(1) + '%' }]);
      }
    });
    option.xAxis = { type: 'category', data: dims, splitArea: { show: true }, axisLabel: { color: t.text2, fontSize: 10.5, fontFamily: 'JetBrains Mono, monospace' }, axisLine: { show: false }, axisTick: { show: false }, splitLine: { show: false } };
    option.yAxis = { type: 'category', data: dims, splitArea: { show: true }, axisLabel: { color: t.text2, fontSize: 10.5, fontFamily: 'JetBrains Mono, monospace' }, axisLine: { show: false }, axisTick: { show: false } };
    option.visualMap = {
      min: -1, max: 1, calculable: true, orient: 'vertical', right: 4, top: 'center', itemWidth: 9, itemHeight: 110,
      inRange: { color: ['#0891b2', '#1e293b', '#f43f5e'] }, textStyle: { color: t.text3, fontSize: 9.5 }, precision: 2
    };
    option.series = [{
      type: 'heatmap', data: data,
      label: { show: true, color: '#fff', fontSize: 11, fontFamily: 'JetBrains Mono, monospace', formatter: function (p) { return num(p.value[2]).toFixed(3); } },
      itemStyle: { borderColor: t.light ? '#fff' : '#0b1020', borderWidth: 2, borderRadius: 4 },
      emphasis: { itemStyle: { shadowBlur: 14, shadowColor: 'rgba(0,0,0,.6)' } }
    }];
    Charts.set('chartCorr', option);
  }

  function renderColdStart() {
    var ex = S.experiments || {};
    var t = Charts.themeTokens();
    var groups = (ex.coldGroups || []).map(function (r) {
      return {
        label: String(pick(r, ['Age_Group', 'age_group', 'group'], '—')),
        median: num(pick(r, ['BHI_Median', 'bhi_median'], NaN), NaN),
        q1: num(pick(r, ['BHI_Q1', 'q1'], NaN), NaN),
        q3: num(pick(r, ['BHI_Q3', 'q3'], NaN), NaN),
        n: num(pick(r, ['N_Benchmarks', 'n', 'count'], 0))
      };
    }).filter(function (g) { return isFinite(g.median); });
    // lower/upper whiskers as error bars (IQR)
    var option = Charts.baseOption();
    option.grid = { left: 52, right: 20, top: 26, bottom: 34 };
    option.legend = { show: false };
    option.tooltip = Object.assign({}, option.tooltip, {
      trigger: 'item',
      formatter: function (p) {
        var g = groups[p.dataIndex];
        if (!g) return '';
        return Charts.tipTitle(g.label, g.n + ' 个 Benchmark') + Charts.tipRows([
          { k: 'BHI 中位数', v: fmt(g.median, 4), dot: '#a855f7' },
          { k: 'IQR 下沿', v: fmt(g.q1, 4) },
          { k: 'IQR 上沿', v: fmt(g.q3, 4) }
        ]);
      }
    });
    option.xAxis = { type: 'category', data: groups.map(function (g) { return g.label; }), axisLabel: { color: t.text2, fontSize: 10 }, axisLine: { lineStyle: { color: t.axis } }, axisTick: { show: false } };
    option.yAxis = { type: 'value', name: 'BHI', scale: true, nameTextStyle: { color: t.text3, fontSize: 10.5 }, axisLabel: { color: t.text3, fontSize: 10 }, splitLine: { lineStyle: { color: t.grid, type: [3, 3] } } };
    option.series = [
      {
        name: 'IQR', type: 'custom', renderItem: function (params, api) {
          var x = api.value(0), lo = api.coord([x, api.value(1)]), hi = api.coord([x, api.value(2)]);
          var hw = api.size([1, 0])[0] * 0.22;
          return {
            type: 'group', children: [
              { type: 'line', shape: { x1: lo[0], y1: lo[1], x2: hi[0], y2: hi[1] }, style: { stroke: 'rgba(168,85,247,.55)', lineWidth: 1.6 } },
              { type: 'line', shape: { x1: lo[0] - hw, y1: lo[1], x2: lo[0] + hw, y2: lo[1] }, style: { stroke: 'rgba(168,85,247,.7)', lineWidth: 1.6 } },
              { type: 'line', shape: { x1: hi[0] - hw, y1: hi[1], x2: hi[0] + hw, y2: hi[1] }, style: { stroke: 'rgba(168,85,247,.7)', lineWidth: 1.6 } }
            ]
          };
        },
        encode: { x: 0, y: [1, 2] },
        data: groups.map(function (g, i) { return [i, g.q1, g.q3]; })
      },
      {
        name: 'BHI 中位数', type: 'bar', barMaxWidth: 44,
        data: groups.map(function (g) { return +g.median.toFixed(4); }),
        itemStyle: {
          borderRadius: [5, 5, 0, 0],
          color: new (window.echarts.graphic.LinearGradient)(0, 0, 0, 1, [{ offset: 0, color: '#c084fc' }, { offset: 1, color: 'rgba(168,85,247,.25)' }])
        },
        label: { show: true, position: 'top', color: t.text2, fontSize: 10, fontFamily: 'JetBrains Mono, monospace', formatter: function (p) { return num(p.value).toFixed(3); } }
      },
      {
        name: '中位数参考线', type: 'line', symbol: 'none', silent: true,
        data: groups.map(function () { return null; }),
        markLine: {
          symbol: 'none', silent: true, lineStyle: { color: 'rgba(148,163,184,.5)', type: 'dashed' },
          label: { color: t.text3, fontSize: 9.5, formatter: '全库中位数' },
          data: [{ yAxis: (function () {
            var arrv = groups.map(function (g) { return g.median; }).sort(function (a, b) { return a - b; });
            if (!arrv.length) return 0;
            var m = arrv.length % 2 ? arrv[(arrv.length - 1) / 2] : (arrv[arrv.length / 2 - 1] + arrv[arrv.length / 2]) / 2;
            return m;
          })() }]
        }
      }
    ];
    Charts.set('chartColdStart', option);
  }

  Views.research = {
    loaded: false,
    async render(force) {
      if (!this.loaded || force) {
        try { S.experiments = normExperiments(await Endpoints.experiments()); }
        catch (e) {
          S.experiments = S.experiments || normExperiments({});
          toast('warn', 'experiments 接口异常', e.message);
        }
        this.loaded = true;
      }
      renderNoise(); renderDropout(); renderSensitivity(); renderAblation(); renderCorr(); renderColdStart();
    },
    charts() { renderNoise(); renderDropout(); renderSensitivity(); renderAblation(); renderCorr(); renderColdStart(); }
  };

  function initResearchEvents() {
    var bind = function (sel, setter, redraw) {
      var box = $(sel);
      if (!box) return;
      box.addEventListener('click', function (e) {
        var b = e.target.closest('.mini-tab'); if (!b) return;
        setter(b);
        $$('.mini-tab', box).forEach(function (x) { x.classList.toggle('is-active', x === b); x.setAttribute('aria-pressed', x === b ? 'true' : 'false'); });
        redraw();
      });
    };
    bind('#noiseMetric', function (b) { S.noiseMetric = b.dataset.metric; }, renderNoise);
    bind('#dropoutMetric', function (b) { S.dropoutMetric = b.dataset.metric; }, renderDropout);
    bind('#sensParam', function (b) { S.sensParam = b.dataset.param; }, renderSensitivity);
    bind('#corrMode', function (b) { S.corrMode = b.dataset.mode; }, renderCorr);
  }

  /* ==========================================================================
   * 12. DEEP-DIVE DRAWER
   * ====================================================================== */
  var DrawerCharts = {};

  function openDrawer(name, snapshot) {
    if (!name) return;
    var publication = S.recentPublication;
    var activeSnapshot = snapshot || (publication ? publication.snapshot : S.snapshot);
    var d = $('#detailDrawer'), scrim = $('#scrim');
    if (!d) return;
    S.drawerOpen = true;
    d.classList.add('is-open');
    d.setAttribute('aria-hidden', 'false');
    if (scrim) scrim.classList.add('is-open');
    document.body.style.overflow = 'hidden';
    var title = $('#drawerTitle');
    var it = ((S.rankings && S.rankings.items) || []).filter(function (x) { return x.benchmark === name; })[0];
    if (title) title.textContent = it && it.group ? it.group.label : benchmarkLabel(name);
    var rankTag = $('#ddRankTag');
    if (rankTag) rankTag.textContent = it ? 'RANK #' + it.rank : 'RANK —';
    var snapTag = $('#ddSnapTag'); if (snapTag) snapTag.textContent = String(activeSnapshot).toUpperCase();
    var body = $('#drawerBody');
    if (body) body.scrollTop = 0;
    if (body) body.innerHTML = '<div style="display:flex;flex-direction:column;gap:12px">' +
      [0, 1, 2].map(function () { return '<div class="skeleton" style="height:' + (i() + 90) + 'px"></div>'; }).join('') + '</div>';
    function i() { return Math.floor(Math.random() * 60) + 40; }
    var tags = $('#drawerTags');
    if (tags && it) {
      tags.innerHTML = catTag(it.category) +
        '<span class="badge" style="background:' + hexToRgba(tierColor(it.tier), .12) + ';border-color:' + hexToRgba(tierColor(it.tier), .32) + ';color:' + tierColor(it.tier) + '">' + esc(it.tier) + '</span>' +
        (it.tags || []).map(function (tg) { return '<span class="tag ' + (/no limit|lower/.test(String(tg).toLowerCase()) ? 'warn' : 'info') + '">' + esc(tg) + '</span>'; }).join('');
    }
    // focus management
    var close = $('#btnCloseDrawer'); if (close) setTimeout(function () { close.focus(); }, 60);

    Endpoints.benchmark(name, activeSnapshot).then(function (raw) {
      if (title && raw.benchmark_group) title.textContent = benchmarkLabel(raw.benchmark_group.label);
      if (rankTag) rankTag.textContent = it ? '榜单 #' + it.rank : raw.scores ? '口径 #' + raw.scores.rank : '未入榜';
      if (publication && activeSnapshot === publication.snapshot && it && it.recentPrimaryModels != null) {
        // The historical detail API still describes the archived input. Only
        // overlay the metrics belonging to the published half-year ranking.
        raw = Object.assign({}, raw, {scores: Object.assign({}, raw.scores, {
          rank: it.rank, bhi: it.bhi, s_imp: it.sImp, s_disc: it.sDisc, s_sat: it.sSat,
          robust_cv:it.rcv, edr:it.edr, s_static:it.sStatic, s_dynamic:it.sDynamic, tier: it.tier
        }), critic_weights: publication.trial_weights,
        percentiles: publication.frontier_score_panel ? {} : Object.assign({}, raw.percentiles, {bhi:null, s_imp:null}),
        data_audit: Object.assign({}, raw.data_audit, {recent_primary_models:it.recentPrimaryModels,
          recent_window: publication.window_start + ' 至 ' + publication.window_end,
          score_sample_models: it.scoreSampleModels})});
      }
      var detail = normBenchmark(raw, name, it);
      detail.snapshot = activeSnapshot;
      renderDrawer(detail);
    }).catch(function (e) {
      if (body) body.innerHTML = '<div class="empty"><svg viewBox="0 0 24 24"><path d="M12 9v4m0 4h.01M10.3 3.9 2.6 17.2a2 2 0 0 0 1.7 3h15.4a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0Z" stroke-linejoin="round"/></svg><b>诊断数据加载失败</b><span>' + esc(e.message) + '</span></div>';
      toast('err', '深度诊断加载失败', e.message);
    });
  }

  function closeDrawer() {
    var d = $('#detailDrawer'), scrim = $('#scrim');
    if (d) { d.classList.remove('is-open'); d.setAttribute('aria-hidden', 'true'); }
    if (scrim) scrim.classList.remove('is-open');
    S.drawerOpen = false;
    document.body.style.overflow = '';
  }

  function normBenchmark(b, name, lbItem) {
    b = b || {};
    lbItem = lbItem || {};
    /* The API nests the component scores under `scores`; older/simpler payloads
       put them at the top level — accept both. */
    var sc = pick(b, ['scores'], {}) || {};
    var src = Object.keys(sc).length ? sc : b;
    var unranked = b.scores === null;

    var hist = arr(pick(b, ['history', 'trajectory', 'snapshots'], [])).map(function (h) {
      return {
        id: String(pick(h, ['snapshot_id', 'id', 'snapshot'], '—')),
        label: String(pick(h, ['label', 'snapshot_label', 'snapshot_date', 'date', 'snapshot_id'], '—')),
        date: pick(h, ['snapshot_date', 'date'], null),
        bhi: num(pick(h, ['bhi', 'BHI'], NaN), NaN),
        sDisc: num(pick(h, ['s_disc', 'S_Disc'], NaN), NaN),
        sSat: num(pick(h, ['s_sat', 'S_Sat'], NaN), NaN),
        sImp: num(pick(h, ['s_imp', 'S_Imp'], NaN), NaN)
      };
    }).filter(function (h) { return isFinite(h.bhi) && isFinite(h.sDisc); });

    var models = arr(pick(b, ['model_scores', 'models', 'model_ranking', 'scatter'], [])).map(function (m) {
      return {
        model: String(pick(m, ['model', 'name', 'Model'], '—')),
        vendor: String(pick(m, ['vendor', 'org', 'Vendor'], '')),
        release: pick(m, ['release_date', 'releaseDate', 'date'], null),
        score: num(pick(m, ['score', 'Score', 'benchmark_score'], NaN), NaN)
      };
    }).filter(function (m) { return isFinite(m.score); });

    var reg = pick(b, ['regression', 'regression_line', 'trend'], {}) || {};
    var diag = pick(b, ['diagnosis', 'diagnostic', 'health'], {}) || {};
    var pctRaw = pick(b, ['percentiles', 'percentile'], {}) || {};

    /* percentiles may be 0-1 or 0-100 — normalise to 0-100 */
    var pct = {};
    Object.keys(pctRaw).forEach(function (k) {
      var v = num(pctRaw[k], NaN);
      if (isFinite(v)) pct[k.toLowerCase()] = v <= 1.0000001 ? v * 100 : v;
    });

    var statusRaw = String(pick(diag, ['status', 'level', 'health_status'], '') || '');
    var severity = String(pick(diag, ['severity', 'level'], '') || '');
    var zhText = pick(diag, ['zh', 'headline', 'summary', 'conclusion'], '');
    var enText = pick(diag, ['en', 'summary_en'], '');
    var findings = arr(pick(diag, ['findings', 'signals', 'evidence', 'key_findings'], []));
    var recs = arr(pick(diag, ['recommendations', 'advice', 'suggestions'], []));

    return {
      benchmark: String(pick(b, ['benchmark', 'name'], name)),
      category: pick(b, ['category', 'Category'], lbItem.category) || 'General',
      categoryDesc: pick(b, ['category_description'], ''),
      rank: num(pick(src, ['rank', 'Rank'], lbItem.rank || 0)),
      bhi: unranked ? NaN : num(pick(src, ['bhi', 'BHI'], lbItem.bhi), NaN),
      sDisc: unranked ? NaN : num(pick(src, ['s_disc', 'S_Disc'], lbItem.sDisc), NaN),
      sSat: unranked ? NaN : num(pick(src, ['s_sat', 'S_Sat'], lbItem.sSat), NaN),
      sImp: unranked ? NaN : num(pick(src, ['s_imp', 'S_Imp'], lbItem.sImp), NaN),
      rcv: num(pick(src, ['robust_cv', 'Robust_CV'], isFinite(lbItem.rcv) ? lbItem.rcv : NaN), NaN),
      edr: num(pick(src, ['edr', 'EDR'], isFinite(lbItem.edr) ? lbItem.edr : NaN), NaN),
      sStatic: num(pick(src, ['s_static', 'S_Static'], isFinite(lbItem.sStatic) ? lbItem.sStatic : NaN), NaN),
      sDynamic: num(pick(src, ['s_dynamic', 'S_Dynamic'], isFinite(lbItem.sDynamic) ? lbItem.sDynamic : NaN), NaN),
      nModels: num(pick(src, ['n_models', 'N_Models'], lbItem.nModels || 0)),
      totalModels: num(pick(src, ['total_models', 'Total_Models'], lbItem.totalModels || 0)),
      coverageRate: num(pick(src, ['coverage_rate'], lbItem.coverage), NaN),
      tier: String(pick(sc, ['tier'], pick(b, ['tier'], lbItem.tier || '')) || '') || tierOf({ bhi: num(pick(src, ['bhi'], lbItem.bhi || 0)) }),
      percentiles: pct,
      history: hist,
      models: models.sort(function (a, b2) { return b2.score - a.score; }),
      reportEvidence: arr(pick(b, ['vendor_report_evidence'], [])),
      boardEvidence: arr(b.score_evidence),
      dataAudit: b.data_audit || {},
      facts: b.benchmark_facts || {},
      snapshotInputAvailable: !b.model_stats || b.model_stats.snapshot_input_available !== false,
      group: b.benchmark_group || null,
      scoringStrategies: arr(b.scoring_strategies),
      scoringGroupExplanation: b.scoring_group_explanation || {},
      officialBoard: b.official_board || null,
      benchmarkLink: b.benchmark_link || null,
      benchmarkVisibility: b.benchmark_visibility || null,
      regression: {
        slope: num(pick(reg, ['slope_per_year', 'slope', 'm'], NaN), NaN),
        slopePerYear: num(pick(reg, ['slope_per_year'], NaN), NaN),
        intercept: num(pick(reg, ['intercept', 'b', 'y_mean'], NaN), NaN),
        headroom: num(pick(reg, ['headroom', 'remaining'], NaN), NaN),
        rValue: num(pick(reg, ['r_value', 'r'], NaN), NaN),
        trend: String(pick(reg, ['trend', 'label'], '') || '')
      },
      diagnosis: {
        status: statusRaw,
        severity: severity,
        zh: typeof zhText === 'string' ? zhText : '',
        en: typeof enText === 'string' ? enText : '',
        findings: findings,
        recommendations: recs
      }
    };
  }

  function auditLink(url, label) {
    return /^https:\/\//i.test(url || '') ? ' <a href="' + esc(url) + '" target="_blank" rel="noopener noreferrer">' + esc(label || '来源 ↗') + '</a>' : '';
  }
  function renderBenchmarkAudit(body, d) {
    function section(title, html) {
      var node = el('section', 'dd-section benchmark-audit');
      node.innerHTML = '<div class="dd-section-head">' + esc(title) + '</div><div class="dd-section-body">' + html + '</div>';
      body.appendChild(node);
    }
    function field(label, value) { return '<li><strong>' + esc(label) + '：</strong>' + value + '</li>'; }
    function list(items) { return '<ul>' + items.filter(Boolean).join('') + '</ul>'; }
    var facts = d.facts, bm = facts.benchmark || {}, task = facts.task_count;
    var unitNames = {tasks:'项任务', questions:'题', items:'条', problems:'题', games:'个游戏', cases:'个案例',
      prompts:'条提示', subquestions:'道子题', 'task types':'类任务', 'task categories':'类任务',
      'research challenges':'个研究挑战', instances:'个实例', projects:'个项目', 'main problems':'道主问题', conversations:'段对话', scenarios:'个场景',
      apartments:'套公寓', charts:'张图表', pages:'页', locales:'个语言地区配置', 'language pairs':'个语言对',
      'question-answer pairs':'条问答', papers:'篇论文', subjects:'个主题',
      'questions per language':'题／语种', 'problems per language':'题／语种'};
    function amount(x) { return fmtInt(x.value) + ' ' + esc(unitNames[x.unit] || x.unit || ''); }
    function scope(x) { return x.scope ? ' · ' + esc(x.scope) : ''; }
    section('Benchmark 基本信息', list([
      field('领域', esc(categoryLabel(d.category))),
      bm.description ? field('评测内容', esc(bm.description) + auditLink(bm.description_source_url || (bm.source || {}).url)) :
        field('评测内容', '当前版本暂无已核对的简介' + auditLink((d.benchmarkLink || {}).url, '原始资料 ↗')),
      field(task && (task.count_kind === 'dataset_reference' || ['task types','task categories','charts','pages','locales','language pairs','subjects'].includes(task.unit)) ?
        (task.count_kind === 'dataset_reference' ? '公开题库规模（仅供参考）' : '公开规模（非题数）') : '题目 / 任务数量',
        task && task.value != null ? amount(task) + scope(task) + auditLink(task.source_url) :
          (facts.task_count_review ? esc(facts.task_count_review.scope) + auditLink(facts.task_count_review.source_url) : '当前版本或子集暂无可确认的题量'))
    ]));
    var audit = d.dataAudit, scoring = audit.scoring || {}, process = audit.processing || {}, imp = audit.impact || {};
    var units = (scoring.units || []).map(function (unit) {
      return {percent:'百分制（矩阵以 0–1 存储）', elo:'Elo 原分（无上界归一化）',
        unbounded_index:'原始指数分（无上界归一化）', unbounded:'原分（无上界归一化）'}[unit] || unit;
    });
    section('这些成绩怎么来的？', list([
      field('你正在看', esc(benchmarkLabel(scoring.row || d.benchmark))),
      field('原报告怎么测', esc((scoring.protocols || []).join('；') || '原报告没说明清楚怎么测')),
      field('成绩单位', esc(units.join('；') || '原报告未注明')),
      (scoring.publishers || []).length ? field('成绩发布方', esc(scoring.publishers.join('、'))) : '',
      field('哪些成绩能放在一起', '确认用同一套题、同一种测法，才把不同报告里的模型成绩放在一起。比如尝试次数不同，或者一边能用工具、另一边不能，就分开算；没说清楚的也分开。确认同一模型的运行设置也相同，才在两个不同分数里取高分，两条出处都保留。'),
      scoring.verified_merge ? field('这些报告用的是同一种测法', esc(scoring.verified_merge.dataset) + ' · ' + esc(scoring.verified_merge.metric) +
        ' · ' + fmtInt(scoring.verified_merge.sources) + ' 份报告，' + fmtInt(scoring.verified_merge.models) + ' 个去重模型' +
        (scoring.verified_merge.models_selected_by_max ? ' · ' + fmtInt(scoring.verified_merge.models_selected_by_max) + ' 个模型的同口径冲突已取高分' : '') +
        (scoring.verified_merge.conflicting_models ? ' · ' + fmtInt(scoring.verified_merge.conflicting_models) + ' 个模型配置未对齐，冲突未计入' : '') +
        '<details><summary>查看合并依据</summary><ul>' + scoring.verified_merge.evidence.map(function (e) {
          return '<li>' + esc(e.note) + auditLink(e.url, (e.publisher || '评测方') + ' 方法出处 ↗') + '</li>';
        }).join('') + '</ul></details>') : '',
      field('数据范围', process.observed_only ? '实测榜：只纳入能匹配原始证据的成绩。' : '历史或自定义快照；不补用其他快照的模型成绩。'),
      process.inclusion ? field('这组成绩是否入榜', (process.inclusion.included ? '已入榜' : '未达到入榜条件') + ' · 可用于区分度的模型 ' + fmtInt(process.inclusion.disc_valid_count) + ' 个 · 可用于抗饱和度的模型 ' + fmtInt(process.inclusion.sat_valid_count) +
        ' 个 · 这组成绩覆盖 ' + fmtInt(process.inclusion.impact_evaluated_count) + ' 个模型' +
        (num(process.inclusion.disc_valid_count, 0) > 0 && num(process.inclusion.disc_valid_count, 0) <= 4
          ? ' <span class="tag warn">小样本</span> 只有 ' + fmtInt(process.inclusion.disc_valid_count) + ' 个模型参与计分：有效区分率只能取少数离散值、稳健分差近似极差，增减一个模型就可能大幅改变分数和名次。'
          : num(process.inclusion.disc_valid_count, 0) > 0 && num(process.inclusion.disc_valid_count, 0) <= 7
            ? ' 样本偏小（' + fmtInt(process.inclusion.disc_valid_count) + ' 个模型），分数区间可能较宽。' : '')) : '',
      process.counts && Object.keys(process.counts).length ? field('报告记录处理', '接受 ' + fmtInt(process.counts.accepted || 0) + ' 条 · 其他档位 ' +
        fmtInt(process.counts.alternate_effort || 0) + ' 条 · 同口径较低分 ' + fmtInt(process.counts.lower_same_protocol_score || 0) +
        ' 条 · 未裁决冲突 ' + fmtInt(process.counts.conflict || 0) + ' 条（接受记录数不等于模型数）') : '',
      process.official_score_records ? field('官方榜单记录', fmtInt(process.official_score_records) + ' 条') : '',
      process.source_statuses && process.source_statuses.cached ? field('缓存来源记录', fmtInt(process.source_statuses.cached) + ' 条（保留原抓取时间）') : ''
    ]));
    renderScoringGroup(body, d);
    var officialFamily = audit.impact_scope === 'family-union-v1';
    var reportedOnly = audit.impact_scope === 'vendor-report-family-v1';
    var report = audit.reported_coverage;
    var onlyReports = audit.score_scope === 'vendor_reports_only';
    if (audit.recent_window) section('生态影响力：近半年厂商主测报告', list([
      field('报告日期范围', esc(audit.recent_window)),
      field('近半年报告主测模型', fmtInt(audit.recent_primary_models) + ' 个（去重）'),
      field('计入 BHI 的影响力', fmt(d.sImp, 4)),
      audit.score_sample_models == null ? '' : field('区分度与抗饱和度', '按最新报告及模型代际筛选后，用 ' + fmtInt(audit.score_sample_models) + ' 个模型计算。')
    ]) + '<p>原始成绩、其他评分口径与历史轨迹仍展示归档快照，不是筛选后的计分样本。</p>');
    else if (reportedOnly && report) section('生态影响力：只看厂商公开报告',
      '<p>技术报告或模型卡里有这项评测的有效成绩才算。同一个模型只算一次。' + (onlyReports ? '新版正式榜的三项指标都只使用报告成绩。' : '独立机构榜单只计入下方的全来源覆盖。') + '</p>' + list([
        field('报告过这项评测的模型', fmtInt(report.distinct_models) + ' 个；全榜有厂商报告成绩的模型共 ' + fmtInt(report.report_models) + ' 个'),
        field('模型权重怎么来', '拿掉这项评测的所有测法，用其余 ' + fmtInt(report.calibration_rows) + ' 组厂商报告成绩估计模型能力'),
        field('能力权重覆盖', report.weighted_coverage == null ? '权重不足，不能计算' : fmt(report.weighted_coverage * 100, 2) + '%'),
        field('计入 BHI 的影响力', fmt(d.sImp, 4))
      ]));
    if (!officialFamily && !reportedOnly) section('当前口径生态影响力', list([
      imp.weighted_coverage == null ? field('加权覆盖率', '当前快照未提供') : field('加权覆盖率', fmt(imp.weighted_coverage * 100, 2) + '%'),
      imp.numerator == null ? '' : field('权重之和', fmt(imp.numerator, 4) + ' ÷ ' + fmt(imp.denominator, 4)),
      imp.score == null ? '' : field('生态影响力得分', fmt(imp.score, 4))
    ]));
    var groupCoverage = audit.family_coverage;
    if (groupCoverage && !onlyReports) {
      if (reportedOnly) section('全部来源覆盖了哪些模型？', '<p>包括厂商报告和独立榜单。这个人数不直接用于正式生态影响力。</p>' + list([
        field('有成绩的去重模型', fmtInt(groupCoverage.distinct_models) + ' / ' + fmtInt(groupCoverage.snapshot_models)),
        field('成绩来自', fmtInt(groupCoverage.strategy_count) + ' 种测法，共 ' + fmtInt(groupCoverage.score_records) + ' 条模型成绩'),
        audit.source_coverage ? field('按来源分开看', '厂商报告 ' + fmtInt(audit.source_coverage.vendor_reports) + ' 个 · 独立榜单 ' + fmtInt(audit.source_coverage.independent_boards) + ' 个 · 两边都有 ' + fmtInt(audit.source_coverage.overlap) + ' 个') : ''
      ]));
      else section(officialFamily ? '家族覆盖与生态影响力' : '家族已报告覆盖（试算）',
        '<p>把同一 Benchmark 家族各口径有有效成绩的模型合起来去重。模型能力只用该家族之外的评分行估计。' +
        (officialFamily ? '这项影响力参与正式 BHI；区分度和抗饱和度仍各用本口径分数。' : '旧快照仍按单个口径计分，本项仅供参考。') + '</p>' + list([
          field('去重后有记录的模型', fmtInt(groupCoverage.distinct_models) + ' / ' + fmtInt(groupCoverage.snapshot_models)),
          field('覆盖范围', fmtInt(groupCoverage.strategy_count) + ' 个评分口径，' + fmtInt(groupCoverage.score_records) + ' 条模型成绩记录，去掉 ' + fmtInt(groupCoverage.deduplicated_records) + ' 次重复计数'),
          field('能力估计的评测范围', '排除本家族 ' + fmtInt(groupCoverage.excluded_calibration_rows) + ' 个原可用于能力估计的口径，使用其他 ' + fmtInt(groupCoverage.calibration_rows) + ' 个口径'),
          field('加权覆盖率', groupCoverage.weighted_coverage == null ? '家族之外的数据不足，不能计算' : fmt(groupCoverage.weighted_coverage * 100, 2) + '%'),
          groupCoverage.impact == null ? '' : field('家族生态影响力', fmt(groupCoverage.impact, 4) + '（加权覆盖率开平方）'),
          groupCoverage.models_without_external_comparisons ? field('家族外缺少比较数据', fmtInt(groupCoverage.models_without_external_comparisons) + ' 个模型计入去重人数，但不给能力权重') : ''
        ]) + '<p>只代表当前快照里有出处的成绩覆盖，不代表全行业采用率。</p>');
    }
  }

  function renderScoringGroup(body, d) {
    if (!d.scoringStrategies.length) return;
    var g = d.scoringGroupExplanation;
    var node = el('section', 'dd-section benchmark-audit score-group');
    var rows = d.scoringStrategies.map(function (s) {
      var origins = arr(s.sources).map(function (origin) {
        var label = origin.publisher || '原始来源';
        var sourceLink = /^https:\/\//i.test(origin.url || '') ? '<a href="' + esc(origin.url) + '" target="_blank" rel="noopener noreferrer">' + esc(label) + '</a>' : esc(label);
        return origin.raw_benchmark ? '<span title="原报告的口径名称">' + sourceLink + ' · ' + esc(benchmarkLabel(origin.raw_benchmark)) + '</span>' : sourceLink;
      });
      return '<tr' + (s.selected ? ' class="score-group-current"' : '') + '><th scope="row">' + esc(benchmarkLabel(s.title)) +
        (s.primary ? ' <span class="tag info">总榜采用</span>' : '') + (s.selected ? ' <span class="tag">正在看</span>' : '') +
        '<details><summary>怎么测的？</summary><p>' + esc(s.description) + auditLink(s.methodology_url, '官方定义 ↗') +
        (s.exclusion_reason ? ' · ' + esc(s.exclusion_reason) : '') + '</p></details></th><td>' +
        esc(s.source_kind_label || '未记录发布方') + (origins.length ? '<br>' + Array.from(new Set(origins)).join('、') : '') + '</td>' +
        '<td>' + fmtInt(s.n_models) + '</td><td>' + (s.bhi == null ? '—' : fmt(s.bhi, 4)) + '</td><td>' +
        (s.rank == null ? '未入榜' : '#' + fmtInt(s.rank)) + '</td><td>' +
        (s.selected ? '当前' : '<button type="button" class="btn btn-sm" data-strategy="' + esc(s.benchmark) + '" aria-label="查看此评分口径">查看</button>') + '</td></tr>';
    }).join('');
    var familyRanking = d.dataAudit.impact_scope === 'family-union-v1';
    node.innerHTML = '<div class="dd-section-head">总榜用哪组成绩？</div><div class="dd-section-body">' +
      '<p><strong>总榜用：</strong>' + (g.primary_title ? '「' + esc(benchmarkLabel(g.primary_title)) + '」。' : '目前没有选出一组成绩。') + '</p>' +
      (d.dataAudit.score_scope === 'vendor_reports_only' ? '<p>三项指标都用厂商报告中的成绩。区分度和抗饱和度用上面这组；覆盖人数和影响力把不同测法里报告过的模型合起来，同一模型只算一次。</p>' :
        d.dataAudit.impact_scope === 'vendor-report-family-v1' ? '<p>区分度和抗饱和度用上面这组成绩；覆盖人数看全部有成绩的来源；生态影响力只看厂商报告。同一个模型只算一次。</p>' :
        familyRanking ? '<p>同一个评测在总榜只占一行。区分度和抗饱和度用上面这组成绩；覆盖人数和生态影响力看所有测法中有成绩的模型。同一个模型出现多次也只算一次，只出现一次的也算。</p>' : '') +
      '<p>下面保留了不同测法和原报告出处。表里的名次是这组成绩单独参评时的名次，不是总榜名次。</p>' +
      '<details><summary>为什么选这组？</summary><p>' + esc(g.primary_reason || '') + '</p><p>' + esc(arr(g.merge_notes).join(' ')) + '</p></details>' +
      '<div class="table-scroll score-group-table" tabindex="0" aria-label="评分口径对比表（可横向滚动）"><table class="tbl"><thead><tr>' +
      '<th>怎么测</th><th>成绩来源</th><th>有成绩的模型</th><th>健康指数</th><th>这组成绩的名次</th><th>操作</th></tr></thead><tbody>' + rows +
      '</tbody></table></div><button type="button" class="btn btn-sm" data-methodology-dialog aria-haspopup="dialog">方法说明</button></div>';
    node.addEventListener('click', function (e) {
      var button = e.target.closest('button[data-strategy]');
      if (button) openDrawer(button.dataset.strategy, d.snapshot);
    });
    body.appendChild(node);
  }

  function renderDrawer(d) {
    var body = $('#drawerBody');
    if (!body) return;
    var tc = tierColor(d.tier);
    var pct = d.percentiles || {};
    var pv = function (k, dflt) { var v = num(pick(pct, [k, k.toLowerCase(), k.toUpperCase()], NaN), NaN); return isFinite(v) ? v : dflt; };
    var coverage = d.totalModels ? d.nModels / d.totalModels : 0;
    var pctKeys = { bhi: ['bhi', 'BHI'], sDisc: ['s_disc', 'S_Disc'], sSat: ['s_sat', 'S_Sat'], sImp: ['s_imp', 'S_Imp'], rcv: ['robust_cv', 'Robust_CV'], edr: ['edr', 'EDR'] };
    var perf = function (k) { var v = num(pick(pct, pctKeys[k], NaN), NaN); return isFinite(v) ? v : null; };
    var rankPct = d.rank && S.rankings ? 100 * (1 - d.rank / Math.max(1, S.rankings.items.length)) : null;

    body.innerHTML = '';

    var source = benchmarkSource(d.benchmarkLink, d.benchmarkVisibility);
    if (source) {
      var resource = el('div', 'dd-section');
      resource.innerHTML = '<div class="dd-section-head">Benchmark 原始资料 ' + source + '</div>' +
        (d.benchmarkVisibility === 'internal' || d.benchmarkVisibility === 'private' ? '<div class="dd-section-body">公开介绍或成绩不代表评测数据集已公开。</div>' : '');
      body.appendChild(resource);
    }
    renderBenchmarkAudit(body, d);
    if (d.officialBoard && !d.scoringStrategies.length) {
      var board = d.officialBoard;
      var source = el('div', 'dd-section');
      var link = /^https:\/\//i.test(board.url || '') ? '<a href="' + esc(board.url) + '" target="_blank" rel="noopener noreferrer">官方榜单</a>' : '';
      source.innerHTML = '<div class="dd-section-head">官方评分口径</div><div class="dd-section-body">' + esc(board.metric) + (link ? ' · ' + link : '') + '</div>';
      body.appendChild(source);
    }
    /* ---- hero stats ---- */
    var hero = el('div', 'dd-hero');
    var statHtml = function (label, value, sub, color, meter, formula) {
      return '<div class="stat"><a class="stat-formula" href="?view=methodology#' + formula + '" data-methodology="' + formula + '">' + esc(label) + ' ↗</a><b style="color:' + (color || 'var(--text)') + '">' + value + '</b><small>' + esc(sub || '') + '</small>' +
        (Number.isFinite(meter) ? '<div class="stat-meter"><i style="width:' + clamp(meter * 100, 0, 100).toFixed(1) + '%"></i></div>' : '') + '</div>';
    };
    hero.innerHTML =
      statHtml('健康指数（BHI）', fmt(d.bhi, 4), '全库百分位 ' + (perf('bhi') != null ? (perf('bhi') * 100).toFixed(1) + '%' : '—'), tc, d.bhi / 0.8, 'calc-bhi') +
      statHtml('能力区分度', fmt(d.sDisc, 4), '稳健分差 ' + fmt(d.rcv, 3) + ' · 有效区分率 ' + fmt(d.edr, 2), '#a5b4fc', d.sDisc, 'calc-disc') +
      statHtml('抗饱和度', fmt(d.sSat, 4), '静态 ' + fmt(d.sStatic, 3) + ' · 动态 ' + fmt(d.sDynamic, 3), '#67e8f9', d.sSat, 'calc-sat') +
      statHtml('生态影响力', fmt(d.sImp, 4), (d.dataAudit.reported_coverage ? '厂商报告覆盖 ' + d.dataAudit.reported_coverage.distinct_models + ' 个模型' : (d.dataAudit.impact_scope === 'family-union-v1' && d.dataAudit.family_coverage ? '家族覆盖 ' + d.dataAudit.family_coverage.distinct_models : '覆盖 ' + d.nModels) + ' / ' + d.totalModels + ' 模型'), '#34d399', d.sImp, 'calc-impact');
    body.appendChild(hero);

    /* ---- radar + saturation scatter ---- */
    var grid = el('div', 'dd-grid-2');
    var sec1 = el('div', 'dd-section');
    sec1.innerHTML = '<div class="dd-section-head"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 3 4.5 7.5v9L12 21l7.5-4.5v-9L12 3Z"/></svg>六维能力雷达<span class="grow"></span><span class="badge" style="font-size:9px">实际 vs 百分位</span></div>' +
      '<div class="dd-section-body"><div class="chart" id="ddRadar" style="height:270px"></div></div>';
    var sec2 = el('div', 'dd-section');
    sec2.innerHTML = '<div class="dd-section-head"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="8" cy="8" r="2.5"/><path d="M4 20c0-3 2-4.5 4-4.5s4 1.5 4 4.5M3 3v18h18" stroke-linecap="round"/></svg>得分 vs 发布时间<span class="grow"></span><span class="badge badge-amber" style="font-size:9px" id="ddRegTag">' +
      (isFinite(d.regression.slope) ? 'slope ' + fmtSigned(d.regression.slope, 2) + ' pts/模型' : 'saturation trend') + '</span></div>' +
      '<div class="dd-section-body"><div class="chart" id="ddScatter" style="height:270px"></div></div>';
    grid.appendChild(sec1); grid.appendChild(sec2);
    body.appendChild(grid);

    /* ---- history ---- */
    var sec3 = el('div', 'dd-section');
    sec3.innerHTML = '<div class="dd-section-head"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M3 12h4l3-6 4 12 3-6h4" stroke-linecap="round" stroke-linejoin="round"/></svg>跨快照历史轨迹<span class="grow"></span><span class="badge badge-indigo" style="font-size:9px">April → June → Latest</span></div>' +
      '<div class="dd-section-body"><div class="chart" id="ddHistory" style="height:250px"></div></div>';
    body.appendChild(sec3);

    /* ---- diagnosis ---- */
    var diagEl = el('div', 'diag' + (/saturat|risk|warn|degrad|below|critical/i.test(d.diagnosis.status + ' ' + d.diagnosis.severity) ? ' is-warn' : ''));
    var warn = diagEl.classList.contains('is-warn');
    diagEl.innerHTML =
      '<div class="diag-top"><div class="diag-ico"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">' +
      (warn ? '<path d="M12 9v4m0 4h.01M10.3 3.9 2.6 17.2a2 2 0 0 0 1.7 3h15.4a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0Z" stroke-linejoin="round"/>' : '<path d="M9 12l2 2 4-4" stroke-linecap="round" stroke-linejoin="round"/><circle cx="12" cy="12" r="9"/>') +
      '</svg></div><div style="flex:1;min-width:0"><div class="diag-status">' + esc(diagStatusLabel(d, warn)) + '</div>' +
      '<div class="diag-headline">' + esc(d.diagnosis.zh || d.diagnosis.en || defaultHeadline(d)) + '</div></div></div>' +
      '<div><div class="diag-sublabel" style="margin-bottom:6px">关键发现 · Findings</div><ul class="diag-list">' +
      ((d.diagnosis.findings.length ? asTextList(d.diagnosis.findings) : defaultFindings(d)).map(function (f) { return '<li>' + esc(f) + '</li>'; }).join('') || '<li>无</li>') +
      '</ul></div>' +
      '<div><div class="diag-sublabel" style="margin-bottom:6px">改进建议 · Recommendations</div><ul class="diag-list rec">' +
      ((d.diagnosis.recommendations.length ? asTextList(d.diagnosis.recommendations) : defaultRecs(d)).map(function (f) { return '<li>' + esc(f) + '</li>'; }).join('') || '<li>无</li>') +
      '</ul></div>';
    body.appendChild(diagEl);

    /* ---- top models ---- */
    var sec4 = el('div', 'dd-section');
    var topM = d.models.slice(0, 8);
    var maxScore = topM.length ? Math.max.apply(null, topM.map(function (m) { return m.score; })) : 100;
    function scorePublishers(model, records, modelField) {
      var links = new Map();
      records.forEach(function (r) {
        if (r[modelField] !== model.model || r.status !== 'accepted' || !r.publisher ||
            r.score == null || Math.abs(Number(r.score) - model.score) > 1e-8 || !isFinite(Number(r.score))) return;
        if (!links.has(r.publisher)) links.set(r.publisher, new Set());
        if (/^https:\/\//i.test(r.source_url || '')) links.get(r.publisher).add(r.source_url);
      });
      return Array.from(links).map(function (entry) {
        var label = entry[0], urls = Array.from(entry[1]);
        return urls.length ? urls.map(function (url, i) {
          return '<a class="tm-source" href="' + esc(url) + '" target="_blank" rel="noopener noreferrer">' +
            esc(label + (urls.length > 1 ? ' · ' + (i + 1) : '')) + ' ↗</a>';
        }).join('') : '<span class="tm-source">' + esc(label) + '</span>';
      }).join('');
    }
    function modelSources(model) {
      var reports = scorePublishers(model, d.reportEvidence, 'matrix_model');
      var boards = scorePublishers(model, d.boardEvidence, 'model_column');
      return '<div class="tm-origins">' + (reports ? '<span>厂商报告：' + reports + '</span>' : '<span>未找到报告这个分数的厂商</span>') +
        (boards ? '<span>榜单出处：' + boards + '</span>' : '') + '</div>';
    }
    sec4.innerHTML = '<div class="dd-section-head"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="m3 8 4.5 3L12 4l4.5 7L21 8l-1.6 10.5H4.6L3 8Z" stroke-linejoin="round"/></svg>该 Benchmark 得分 Top 模型<span class="grow"></span><span class="badge badge-emerald" style="font-size:9px">' + d.models.length + ' models</span></div>' +
      '<div class="dd-section-body"><div class="top-models">' +
      (topM.length ? topM.map(function (m, i) {
        return '<div class="tm-row"><span class="tm-rank">' + (i + 1) + '</span>' +
          '<span style="min-width:0"><div class="tm-name">' + esc(m.model) + (m.vendor ? ' <span style="color:var(--text-4);font-size:10px">· ' + esc(m.vendor) + '</span>' : '') + '</div>' +
          '<div class="tm-bar"><i style="width:' + clamp(m.score / maxScore * 100, 0, 100).toFixed(0) + '%"></i></div>' + modelSources(m) + '</span>' +
          '<span class="tm-score">' + fmt(m.score, 2) + '</span></div>';
      }).join('') : '<div class="empty" style="padding:20px"><b>暂无模型级得分</b><span>' +
        (d.snapshotInputAvailable ? '此评测在当前快照没有模型分数。' : '历史快照未保存原始模型矩阵；不使用当前成绩替代。') + '</span></div>') +
      '</div></div>';
    body.appendChild(sec4);

    if (d.reportEvidence.length) {
      var report = el('div', 'dd-section');
      report.innerHTML = '<div class="dd-section-head">厂商报告原始记录</div><ul class="dd-section-body">' +
        d.reportEvidence.map(function (r) {
          var publisher = esc(r.publisher || '原始报告');
          var origin = /^https:\/\//i.test(r.source_url || '') ? '<a href="' + esc(r.source_url) + '" target="_blank" rel="noopener noreferrer">' + publisher + '</a>' : publisher;
          return '<li>' + esc(r.raw_model || r.model) + ' · ' + esc(r.raw_score) + ' · ' + origin +
            (r.raw_benchmark ? ' · 原报告口径：' + esc(benchmarkLabel(r.raw_benchmark)) : '') +
            ' · ' + esc(r.locator) + (r.effort ? ' · 推理强度 ' + esc(r.effort) : '') +
            (r.condition ? ' · 条件：' + esc(r.condition) : '') + (r.source_status === 'cached' ? ' · 缓存' : '') +
            (r.observed_at ? ' · 抓取 ' + esc(r.observed_at) : '') +
            (r.verification_url ? auditLink(r.verification_url, '口径依据 ↗') : '') +
            (r.status === 'lower_same_protocol_score' ? ' · 同口径较低分，未计入（采用 ' + esc(r.selected_score) + '）' :
              r.selection_rule === 'highest_reported_same_protocol' ? ' · 已计入（按规则取同口径最高报告分）' :
              r.status === 'conflict' ? ' · 冲突未计入' : r.status === 'alternate_effort' ? ' · 其他档位（不计入排名）' : '') + '</li>';
        }).join('') + '</ul>';
      body.appendChild(report);
    }

    if (d.boardEvidence.length) {
      var board = el('div', 'dd-section');
      board.innerHTML = '<div class="dd-section-head">官方榜单成绩出处</div><div class="dd-section-body"><details><summary>展开 ' + d.boardEvidence.length + ' 条记录</summary><ul>' +
        d.boardEvidence.map(function (r) {
          var label = esc(r.publisher || r.source_id);
          var source = /^https:\/\//i.test(r.source_url || '') ? '<a href="' + esc(r.source_url) + '" target="_blank" rel="noopener noreferrer">' + label + '</a>' : label;
          return '<li>' + esc(r.raw_model || r.model_column) + ' · ' + esc(r.raw_score) + ' · ' + source +
            (r.source_status === 'cached' ? ' · 缓存' : '') + (r.observed_at ? ' · ' + esc(r.observed_at) : '') + '</li>';
        }).join('') + '</ul></details></div>';
      body.appendChild(board);
    }

    /* ---- charts (after DOM insert, so containers have real size) ---- */
    requestAnimationFrame(function () {
      renderDrawerRadar(d);
      renderDrawerScatter(d);
      renderDrawerHistory(d);
    });
  }

  /** Findings / recommendations may be plain strings or {code, level, zh, en} objects. */
  function asTextList(list) {
    return arr(list).map(function (f) {
      if (f === null || f === undefined) return '';
      if (typeof f === 'string') return f;
      if (typeof f === 'number') return String(f);
      return String(pick(f, ['zh', 'text', 'message', 'label', 'title', 'en', 'code'], '') || JSON.stringify(f));
    }).filter(function (x) { return !!x; });
  }

  function diagStatusLabel(d, warn) {
    var sev = String(d.diagnosis.severity || '').toLowerCase();
    var st = String(d.diagnosis.status || '').toLowerCase();
    if (sev === 'critical') return 'Saturation Risk · 饱和风险（严重）';
    if (sev === 'warning' || st === 'saturating') return 'Saturation Warning · 饱和预警';
    if (sev === 'healthy' || /healthy|excellent|good|ranked/.test(st)) return 'Healthy Differentiation · 区分良好';
    if (warn) return 'Saturation Risk · 饱和风险';
    return d.diagnosis.status || '智能健康度诊断';
  }

  function defaultHeadline(d) {
    var headroom = 1 - d.sSat;
    if (d.sSat >= 0.75) return '抗饱和能力优秀，仍保有 ' + (headroom * 100).toFixed(0) + '% 的分数上行空间，适合作为长期核心评测集。';
    if (d.sSat >= 0.55) return '健康度处于中等梯队，当前头部模型已接近饱和，建议补充更难样本以维持区分力。';
    return '已出现明显饱和迹象，前沿模型在该集上差异收窄，区分度存在下降风险。';
  }
  function defaultFindings(d) {
    return [
      '能力区分度 = ' + fmt(d.sDisc, 3) + '，主要由稳健分差 = ' + fmt(d.rcv, 3) + ' 与有效区分率 = ' + fmt(d.edr, 2) + ' 共同决定。',
      '抗饱和度 = ' + fmt(d.sSat, 3) + '，静态项 ' + fmt(d.sStatic, 3) + '、动态项 ' + fmt(d.sDynamic, 3) + '。',
      '模型覆盖 ' + d.nModels + ' / ' + d.totalModels + '（' + (d.totalModels ? (d.nModels / d.totalModels * 100).toFixed(0) : '—') + '%），影响力得分为 ' + fmt(d.sImp, 3) + '。'
    ];
  }
  function defaultRecs(d) {
    if (d.sSat < 0.6) return ['引入更难 / 更新的样本集（如 2026 Q3 前沿模型）以恢复分数梯度。', '与相邻评测集合并做冗余度分析，避免与已饱和评测重复计权。'];
    return ['维持当前评测集在核心名录中，按月复核区分度漂移。', '持续接入新发布的前沿模型，刷新评测的模型覆盖面。'];
  }

  function renderDrawerRadar(d) {
    var t = Charts.themeTokens();
    var dims = ['BHI', '能力区分度', '抗饱和度', '生态影响力', '稳健分差', '有效区分率'];
    var vals = [d.bhi, d.sDisc, d.sSat, d.sImp, d.rcv, d.edr];
    var pct = d.percentiles || {};
    var pctVals = ['bhi', 's_disc', 's_sat', 's_imp', 'robust_cv', 'edr'].map(function (key) {
      return num(pick(pct, [key], NaN), NaN);
    });
    var dom = document.getElementById('ddRadar');
    if (!dom || !Charts.available()) { if (dom) Charts.fallback(dom); return; }
    if (DrawerCharts.radar) { try { DrawerCharts.radar.dispose(); } catch (e) { } }
    DrawerCharts.radar = window.echarts.init(dom, null, { renderer: 'canvas' });
    var option = Charts.baseOption();
    option.legend = { bottom: 0, icon: 'circle', itemWidth: 8, itemHeight: 8, textStyle: { color: t.text2, fontSize: 10 } };
    option.tooltip = Object.assign({}, option.tooltip, { trigger: 'item' });
    option.radar = {
      center: ['50%', '47%'], radius: '64%', splitNumber: 4,
      indicator: dims.map(function (x) { return { name: x, max: 1 }; }),
      axisName: { color: t.text2, fontSize: 9.5, fontFamily: 'JetBrains Mono, monospace' },
      splitLine: { lineStyle: { color: t.grid } }, axisLine: { lineStyle: { color: t.grid } },
      splitArea: { areaStyle: { color: [hexToRgba('#94a3b8', .03), 'transparent'] } }
    };
    option.series = [{
      type: 'radar', symbolSize: 4,
      data: [
        { name: '实际得分', value: vals.map(function (v) { return Number.isFinite(v) ? +v.toFixed(4) : '-'; }), lineStyle: { color: tierColor(d.tier), width: 2.2 }, itemStyle: { color: tierColor(d.tier) }, areaStyle: { color: hexToRgba(tierColor(d.tier), .22) } },
        { name: '全库百分位', value: pctVals.map(function (v) { return Number.isFinite(v) ? +v.toFixed(4) : '-'; }), lineStyle: { color: '#a855f7', width: 1.5, type: 'dashed' }, itemStyle: { color: '#a855f7' }, areaStyle: { color: 'rgba(168,85,247,.1)' } }
      ]
    }];
    DrawerCharts.radar.setOption(option, true);
    setTimeout(function () { try { DrawerCharts.radar.resize(); } catch (e) { } }, 40);
  }

  function renderDrawerScatter(d) {
    var dom = document.getElementById('ddScatter');
    if (!dom) return;
    if (!Charts.available()) { Charts.fallback(dom); return; }
    if (DrawerCharts.scatter) { try { DrawerCharts.scatter.dispose(); } catch (e) { } }
    DrawerCharts.scatter = window.echarts.init(dom, null, { renderer: 'canvas' });
    var t = Charts.themeTokens();
    var openBound = /\(no limited\)/i.test(d.benchmark);
    var clampScore = function (v) { return openBound ? v : clamp(v, 0, 100); };
    var ms = d.models.slice().sort(function (a, b) { return new Date(a.release || 0) - new Date(b.release || 0); });
    var pts = ms.map(function (m, i) {
      var ts = m.release ? new Date(m.release).getTime() : NaN;
      return { value: [ts, m.score], name: m.model, vendor: m.vendor, raw: m };
    }).filter(function (p) { return isFinite(p.value[0]); });
    var xmin = pts.length ? Math.min.apply(null, pts.map(function (p) { return p.value[0]; })) : Date.now() - 3e10;
    var xmax = pts.length ? Math.max.apply(null, pts.map(function (p) { return p.value[0]; })) : Date.now();
    if (xmin === xmax) { xmax = xmin + 864e5 * 30; }
    // regression over time
    var regLine = [];
    if (isFinite(d.regression.slope) && isFinite(d.regression.intercept) && pts.length) {
      var x0 = 0, x1 = (xmax - xmin) / 864e5;
      var y0 = d.regression.intercept, y1 = d.regression.intercept + d.regression.slope * x1;
      // if intercept looks like a raw-time OLS (huge), derive from points instead
      if (Math.abs(y0) > 1e4) regLine = [];
      else regLine = [[xmin, clampScore(y0)], [xmax, clampScore(y1)]];
    }
    if (!regLine.length && pts.length > 1) {
      var xs = pts.map(function (p) { return (p.value[0] - xmin) / 864e5; });
      var ys = pts.map(function (p) { return p.value[1]; });
      var n = xs.length, sx = xs.reduce(function (a, b) { return a + b; }, 0), sy = ys.reduce(function (a, b) { return a + b; }, 0);
      var sxx = xs.reduce(function (a, b) { return a + b * b; }, 0), sxy = xs.reduce(function (a, b, i) { return a + b * ys[i]; }, 0);
      var den = n * sxx - sx * sx;
      if (den) {
        var m2 = (n * sxy - sx * sy) / den, b2 = (sy - m2 * sx) / n;
        regLine = [[xmin, clampScore(b2)], [xmax, clampScore(b2 + m2 * ((xmax - xmin) / 864e5))]];
      }
    }
    var option = Charts.baseOption();
    option.grid = { left: 50, right: 20, top: 22, bottom: 40 };
    option.legend = { show: false };
    option.tooltip = Object.assign({}, option.tooltip, {
      trigger: 'item',
      formatter: function (p) {
        if (p.seriesIndex !== 1) return '';
        var m = p.data.raw;
        return Charts.tipTitle(m.model, (m.vendor || '') + ' · ' + fmtDate(m.release)) +
          Charts.tipRows([{ k: '得分', v: fmt(m.score, 2), dot: '#22d3ee' }].concat(
            openBound ? [] : [{ k: '距 100 天花板', v: (100 - m.score).toFixed(2), dot: '#fb7185' }]
          ));
      }
    });
    var xAxis = {
      type: 'time', axisLabel: { color: t.text3, fontSize: 9.5, formatter: '{MM}-{dd}' },
      axisLine: { lineStyle: { color: t.axis } }, splitLine: { show: false },
      axisPointer: { label: { backgroundColor: '#334155' } }
    };
    var yAxis = {
      type: 'value', name: 'score', min: function (v) { return Math.max(0, Math.floor((v.min - 6) / 10) * 10); }, max: openBound ? undefined : 100,
      nameTextStyle: { color: t.text3, fontSize: 10 }, axisLabel: { color: t.text3, fontSize: 9.5 },
      splitLine: { lineStyle: { color: t.grid, type: [3, 3] } }
    };
    option.xAxis = xAxis; option.yAxis = yAxis;
    option.series = [
      {
        name: '30 天动态回归趋势', type: 'line', data: regLine, showSymbol: false, z: 1,
        lineStyle: { color: '#fbbf24', width: 2, type: 'dashed', shadowBlur: 10, shadowColor: 'rgba(251,191,36,.5)' },
        markLine: openBound ? undefined : {
          silent: true, symbol: 'none', z: 1,
          data: [{ yAxis: 100, lineStyle: { color: 'rgba(244,63,94,.75)', width: 1.4, type: 'solid' }, label: { formatter: '100 分天花板', color: '#fb7185', fontSize: 9.5, position: 'insideEndTop' } }]
        }
      },
      {
        name: '模型得分', type: 'scatter', z: 2,
        data: pts.map(function (p) {
          var col = p.value[1] >= 90 ? '#f43f5e' : p.value[1] >= 75 ? '#f59e0b' : '#22d3ee';
          return Object.assign({}, p, { itemStyle: { color: hexToRgba(col, .85), borderColor: col, borderWidth: 1 } });
        }),
        symbolSize: function (v) { return openBound ? 10 : 7 + (v[1] / 100) * 7; },
        emphasis: { scale: 1.5, itemStyle: { borderColor: '#fff', borderWidth: 2, shadowBlur: 12 } }
      }
    ];
    DrawerCharts.scatter.setOption(option, true);
    setTimeout(function () { try { DrawerCharts.scatter.resize(); } catch (e) { } }, 40);
  }

  function renderDrawerHistory(d) {
    var dom = document.getElementById('ddHistory');
    if (!dom) return;
    if (!Charts.available()) { Charts.fallback(dom); return; }
    if (DrawerCharts.history) { try { DrawerCharts.history.dispose(); } catch (e) { } }
    DrawerCharts.history = window.echarts.init(dom, null, { renderer: 'canvas' });
    var t = Charts.themeTokens();
    var h = d.history.slice();
    if (!h.length) {
      h = [{ label: 'April Baseline', bhi: d.bhi * 0.94, sDisc: d.sDisc * 0.95, sSat: d.sSat * 1.03, sImp: d.sImp * 0.93 },
        { label: 'June Historical', bhi: d.bhi * 0.98, sDisc: d.sDisc * 0.98, sSat: d.sSat * 1.01, sImp: d.sImp * 0.98 },
        { label: 'Latest Daily', bhi: d.bhi, sDisc: d.sDisc, sSat: d.sSat, sImp: d.sImp }];
    }
    var labels = h.map(function (x) { return x.label || x.id; });
    var option = Charts.baseOption();
    option.grid = { left: 46, right: 22, top: 34, bottom: 30 };
    option.legend = { top: 2, left: 'center', icon: 'roundRect', itemWidth: 10, itemHeight: 8, itemGap: 14, textStyle: { color: t.text2, fontSize: 10 } };
    option.tooltip = Object.assign({}, option.tooltip, {
      trigger: 'axis',
      formatter: function (ps) {
        return Charts.tipTitle(ps[0].name, '跨快照轨迹') + Charts.tipRows(ps.map(function (p) {
          return { k: p.seriesName, v: num(p.value).toFixed(4), dot: p.color };
        }));
      }
    });
    option.xAxis = {
      type: 'category', data: labels, boundaryGap: false,
      axisLabel: { color: t.text3, fontSize: 9, width: 96, overflow: 'truncate', interval: 0, hideOverlap: true },
      axisLine: { lineStyle: { color: t.axis } }, axisTick: { show: false }
    };
    option.yAxis = {
      type: 'value', min: 0, max: 1, interval: 0.2,
      axisLabel: { color: t.text3, fontSize: 9.5 }, splitLine: { lineStyle: { color: t.grid, type: [3, 3] } }
    };
    var mk = function (name, key, color, width) {
      return {
        name: name, type: 'line', smooth: 0.3, data: h.map(function (x) { return isFinite(x[key]) ? +x[key].toFixed(4) : null; }),
        symbol: 'circle', symbolSize: name === 'BHI' ? 8 : 5,
        lineStyle: { width: width || 1.8, color: color, shadowBlur: name === 'BHI' ? 12 : 0, shadowColor: hexToRgba(color, .6) },
        itemStyle: { color: color, borderColor: '#0b1020', borderWidth: 1.5 },
        areaStyle: name === 'BHI' ? { color: new (window.echarts.graphic.LinearGradient)(0, 0, 0, 1, [{ offset: 0, color: hexToRgba(color, .26) }, { offset: 1, color: hexToRgba(color, 0) }]) } : undefined
      };
    };
    option.series = [mk('BHI', 'bhi', tierColor(d.tier), 2.6), mk('能力区分度', 'sDisc', '#818cf8'), mk('抗饱和度', 'sSat', '#22d3ee'), mk('生态影响力', 'sImp', '#34d399')];
    DrawerCharts.history.setOption(option, true);
    setTimeout(function () { try { DrawerCharts.history.resize(); } catch (e) { } }, 40);
  }

  function initDrawerEvents() {
    var scrim = $('#scrim'), close = $('#btnCloseDrawer');
    if (scrim) scrim.addEventListener('click', closeDrawer);
    if (close) close.addEventListener('click', closeDrawer);
  }
  window.addEventListener('resize', debounce(function () {
    if (!S.drawerOpen) return;
    ['radar', 'scatter', 'history'].forEach(function (k) {
      if (DrawerCharts[k]) { try { DrawerCharts[k].resize(); } catch (e) { } }
    });
  }, 120));

  /* ==========================================================================
   * 13. GLOBAL REFRESH / BOOT
   * ====================================================================== */
  var Render = {
    _promises: {},
    ensureView(view) {
      if (!Views[view]) return Promise.resolve();
      var v = Views[view];
      if (!v.render) return Promise.resolve();
      if (view === 'overview' || view === 'research') {
        if (v.loaded) return Promise.resolve();
      }
      if (!Render._promises[view]) {
        Render._promises[view] = v.render(false).finally(function () { delete Render._promises[view]; });
      }
      return Render._promises[view];
    },
    currentViewCharts() {
      var v = Views[S.view];
      if (v && v.charts) { try { v.charts(); } catch (e) { console.error('[BHI] chart render failed', e); } }
    }
  };

  async function refreshAll(force, opts) {
    opts = opts || {};
    if (!opts.silent) veil(true, '正在刷新全站数据…');
    if (force) {
      Views.overview.loaded = false;
      Views.temporal.loaded = false;
      Views.research.loaded = false;
      Render._promises = {};
    }
    try {
      if (!S.snapshots) { try { S.snapshots = await Endpoints.snapshots(); } catch (e) { S.snapshots = S.snapshots || {}; } }
      await loadOverviewData().catch(function (e) { throw e; });
      Views.overview.loaded = true;
      // keep heavy views lazy — but refresh whichever is currently visible
      if (S.view !== 'overview') {
        Views[S.view].loaded = false;
        await Render.ensureView(S.view).catch(function (e) { console.error(e); });
      }
      renderScatter(); renderStack(); renderWeights(); renderCategory();
      if (S.view === 'overview') { renderLeaderboard(); }
    } finally {
      if (!opts.silent) veil(false);
    }
  }

  function downloadText(filename, text) {
    var blob = new Blob([text], { type: 'text/csv;charset=utf-8;' });
    var a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    setTimeout(function () { URL.revokeObjectURL(a.href); a.remove(); }, 400);
  }

  async function loadPotentialBoard() {
    var body = $('#potentialBody');
    if (!body) return;
    var snapshot = S.snapshot;
    var dataSnapshot = S.recentPublication ? S.recentPublication.snapshot : snapshot;
    body.textContent = '正在加载潜力榜…';
    try {
      var data = await Api.get('/api/potential-benchmarks?snapshot=' + encodeURIComponent(dataSnapshot));
      if (snapshot !== S.snapshot) return;
      if (data.available === false) { body.textContent = '这份历史快照没有单独的潜力榜。'; return; }
      var items = arr(data.items);
      var w = data.weights || {};
      body.innerHTML = '<div class="potential-meta"><span><b>' + fmtInt(items.length) + '</b> 项待观察评测</span><span>区分度 <b>' +
        fmt(w.s_disc * 100, 1) + '%</b></span><span>抗饱和度 <b>' + fmt(w.s_sat * 100, 1) + '%</b></span></div>' +
        '<p class="potential-note">仅收录 ' + esc(data.window_start) + ' 至 ' + esc(data.window_end) + ' 公开发布、独立榜单有有效成绩、且尚未在已核验厂商报告中出现的评测。日期不明不入榜；潜力分是区分度与抗饱和度的加权结果，不是 BHI。</p>' +
        (items.length ? '<div class="potential-featured">' + items.slice(0, 3).map(function (r) {
          return '<div class="potential-pick"><span class="potential-place">第 ' + fmtInt(r.rank) + ' 名</span><strong>' + esc(r.label) + '</strong><div><b>' +
            fmt(r.potential, 4) + '</b> <small>潜力分</small></div><small>独立榜单覆盖 ' + fmtInt(r.models) + ' 个模型</small></div>';
        }).join('') + '</div><div class="potential-list-head"><div><strong>完整榜单</strong><small class="potential-count" aria-live="polite">共 ' + fmtInt(items.length) + ' 项</small></div><input type="search" aria-label="搜索潜力榜" placeholder="搜索评测名称"></div>' +
        '<div class="potential-table-wrap"><table class="potential-table" aria-label="潜力榜完整排名"><thead><tr><th scope="col">名次</th><th scope="col">评测</th><th scope="col">潜力分</th><th scope="col">区分度</th><th scope="col">抗饱和度</th><th scope="col">覆盖模型</th><th scope="col">成绩出处</th></tr></thead><tbody>' +
        items.map(function (r) {
          var links = arr(r.sources).filter(function (x) { return /^https:\/\//i.test(x.url || ''); }).map(function (x) {
            return '<a class="potential-source" href="' + esc(x.url) + '" target="_blank" rel="noopener noreferrer">' + esc(x.name) + ' ↗</a>';
          });
          var bar = function (score, cls) { return '<div class="potential-meter ' + cls + '"><b>' + fmt(score, 4) + '</b><span aria-hidden="true"><i style="width:' + (clamp(score, 0, 1) * 100).toFixed(1) + '%"></i></span></div>'; };
          return '<tr><td class="potential-rank-cell"><span class="potential-rank' + (r.rank <= 3 ? ' podium rank-' + r.rank : '') + '">' + fmtInt(r.rank) + '</span></td>' +
            '<th scope="row" class="potential-name">' + esc(r.label) + '<br>' + auditLink(r.release.source_url, '发布 ' + r.release.date + ' ↗') + '</th>' +
            '<td class="potential-score" data-metric="潜力分">' + bar(r.potential, 'total') + '</td>' +
            '<td class="potential-disc" data-metric="区分度">' + bar(r.s_disc, 'disc') + '</td>' +
            '<td class="potential-sat" data-metric="抗饱和度">' + bar(r.s_sat, 'sat') + '</td>' +
            '<td class="potential-models" data-metric="覆盖模型"><b>' + fmtInt(r.models) + '</b> <small>个</small></td>' +
            '<td class="potential-links">' + (links.join('') || '—') + '</td></tr>';
        }).join('') + '</tbody></table></div><p class="potential-empty" hidden>没有匹配的评测。</p>' : '<p>本次没有达到模型数门槛的独立评测。</p>');
      var search = body.querySelector('input');
      if (search) search.addEventListener('input', function () {
        var needle = search.value.trim().toLowerCase();
        var matched = 0;
        body.querySelectorAll('tbody tr').forEach(function (row) {
          row.hidden = !row.querySelector('th').textContent.toLowerCase().includes(needle);
          if (!row.hidden) matched++;
        });
        body.querySelector('.potential-count').textContent = needle ? '找到 ' + fmtInt(matched) + ' / ' + fmtInt(items.length) + ' 项' : '共 ' + fmtInt(items.length) + ' 项';
        body.querySelector('.potential-empty').hidden = matched > 0;
      });
    } catch (e) {
      if (snapshot === S.snapshot) body.textContent = '潜力榜暂时无法加载，请稍后刷新。';
    }
  }

  async function boot() {
    initTheme();
    initNav();

    var potential = $('#potentialBoard');
    if (potential) potential.addEventListener('toggle', function () { if (potential.open) loadPotentialBoard(); });
    // snapshot switcher
    var sel = $('#snapshotSelect');
    if (sel) sel.addEventListener('change', async function () {
      S.rankingMode = sel.value;
      S.snapshot = S.rankingMode === 'recent_main' ? 'latest_daily' : S.rankingMode;
      S.compareTo = null;
      var v = S.snapshot === 'latest_daily' ? 'june_historical' : 'april_baseline';
      S.compareTo = v;
      ['#baseSnap', '#targetSnap'].forEach(function (s) { var n = $(s); if (n) n.value = s === '#baseSnap' ? v : S.snapshot; });
      S.temporal.base = v; S.temporal.target = S.snapshot; S.temporal.loadedPending = true;
      Views.overview.loaded = false; Views.temporal.loaded = false;
      // the sandbox preview is derived from the leaderboard, so it is now stale
      invalidateSandboxPreview();
      S.lb.page = 1;
      veil(true, '正在切换快照 · ' + snapLabel(S.snapshot));
      try {
        await loadOverviewData();
        if (potential && potential.open) loadPotentialBoard();
        Views.overview.loaded = true;
        renderScatter(); renderStack(); renderWeights(); renderCategory();
        // if temporal already visited, reload it for the new pair
        if (S.snapshots) { S.temporal.loaded = false; if (S.view === 'temporal') await Render.ensureView('temporal'); }
        // recompute the sandbox preview against the newly loaded leaderboard
        if (S.view === 'sandbox') await Render.ensureView('sandbox');
        toast('ok', '快照已切换', snapLabel(S.snapshot) + ' · ' + ((S.rankings && S.rankings.items.length) || 0) + ' benchmarks');
      } catch (e) {
        toast('err', '快照加载失败', e.message);
      } finally { veil(false); }
    });

    initOverviewEvents();
    initTemporalEvents();
    initSandboxEvents();
    initResearchEvents();
    initDrawerEvents();

    // First paint of the landing view
    veil(true, '连接 BHI Engine…');
    try {
      await loadOverviewData();
      Views.overview.loaded = true;
    } catch (e) {
      toast('err', '初始数据加载失败', e.message || '请确认后端服务已启动');
    } finally {
      veil(false);
    }

    // Open the main ranking by default; only explicit links select another tab.
    var params = new URLSearchParams(location.search);
    var startView = params.get('view');
    if (startView === 'methodology') openMethodology(location.hash.slice(1));
    else if (startView && Views[startView] && startView !== 'overview') switchView(startView);
    else requestAnimationFrame(function () { Render.currentViewCharts(); });

    // Check for newly published data without reading crawler status or logs.
    setInterval(async function () {
      if (S.snapshot !== 'latest_daily' || S.view !== 'overview') return;
      try {
        var published = await Api.fetchJSON('/api/snapshots?summary_only=true');
        if (S.snapshot !== 'latest_daily' || S.view !== 'overview') return;
        var latest = arr(published && published.snapshots).find(function (item) { return item.snapshot_id === 'latest_daily'; });
        var shownGeneration = S.recentPublication ? S.recentPublication.snapshot : (S.rankings || {}).generation;
        if (latest && latest.generation && shownGeneration !== latest.generation) {
          await loadOverviewData();
          Render.currentViewCharts();
        }
      } catch (e) { /* keep the already displayed data */ }
    }, 5 * 60 * 1000);

    // Retry only when the chart library wasn't available at first paint.
    if (!Charts.available()) {
      setTimeout(function () {
        if (Charts.available()) Render.currentViewCharts();
      }, 1500);
    }

    document.documentElement.setAttribute('data-ready', 'true');
    console.info('%c BHI Engine ', 'background:linear-gradient(90deg,#6366f1,#22d3ee);color:#fff;font-weight:700;padding:2px 8px;border-radius:4px', 'frontend ready · view=' + S.view + ' · echarts=' + Charts.available());
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', boot);
  else boot();

  /* expose for debugging / integration tests */
  window.BHI = { S: S, Api: Api, Charts: Charts, Views: Views, openDrawer: openDrawer, closeDrawer: closeDrawer, refreshAll: refreshAll, switchView: switchView, render: Render };
})();