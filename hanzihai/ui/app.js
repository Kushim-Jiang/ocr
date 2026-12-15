const state = {
  offset: 0,
  q: '',
  filter: 'todo',
  item: null,
  total: 0,
  stats: {},
  models: {},
  loadSeq: 0,
  predictSeq: 0,
  predicting: false,
  pendingNextAdjust: false,
  linkSeq: 0,
  autoSaving: new Set(),
  lastSaved: null,
  history: [],
};
try {
  state.lastSaved = JSON.parse(localStorage.getItem('hanzihai_last_saved') || 'null');
} catch { state.lastSaved = null; }

const $ = (id) => document.getElementById(id);
const els = {
  focus: $('focus'),
  empty: $('empty'),
  modelbar: $('modelbar'),
  banner: $('banner'),
  q: $('q'),
  jump: $('jump'),
  filters: $('filters'),
  result: $('result-text'),
  progressText: $('progress-text'),
  bar: $('bar'),
  miniStats: $('mini-stats'),
  pager: $('pager'),
  prev: $('prev'),
  next: $('next'),
  pageText: $('page-text'),
  pageInput: $('page-input'),
  pageInfo: $('page-info'),
  toast: $('toast'),
  help: $('help'),
  helpPop: $('help-pop'),
  exportBtn: $('export'),
  gotoBtn: $('goto-btn'),
  gotoCount: $('goto-count'),
  gotoModal: $('goto-modal'),
  gotoSummary: $('goto-summary'),
  gotoBody: $('goto-body'),
};

let searchTimer = 0;
let toastTimer = 0;

const SOURCE_LABEL = {
  both: '两模型一致',
  ours: '咱的模型',
  gs: 'GlyphStudio',
  manual: '手动填写',
  ghzh: 'GHZH 辅助',
};
const FILTER_LABEL = {
  all: '全部',
  todo: '未标注',
  annotated: '单字已标',
  ghzh: '有总表',
  uncoded: '无码位',
  coded: '有码位',
};

function fmt(n) {
  return Number(n || 0).toLocaleString('zh-CN');
}

function h(tag, cls, text) {
  const el = document.createElement(tag);
  if (cls) el.className = cls;
  if (text != null) el.textContent = text;
  return el;
}

function toast(msg, err = false) {
  els.toast.textContent = msg;
  els.toast.className = 'toast' + (err ? ' err' : '');
  els.toast.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { els.toast.hidden = true; }, 3200);
}

function banner(text, err = false) {
  if (!text) { els.banner.hidden = true; return; }
  els.banner.textContent = text;
  els.banner.className = 'banner' + (err ? ' err' : '');
  els.banner.hidden = false;
}

function idsNode(text) {
  const frag = document.createDocumentFragment();
  for (const ch of String(text || '')) {
    const cp = ch.codePointAt(0);
    if (cp >= 0x2ff0 && cp <= 0x2fff) frag.appendChild(h('span', 'op', ch));
    else frag.appendChild(document.createTextNode(ch));
  }
  return frag;
}

async function jsonFetch(url, opts) {
  const r = await fetch(url, opts);
  let data = null;
  try { data = await r.json(); } catch { /* ignore */ }
  if (!r.ok || !data || data.ok === false) {
    throw new Error((data && data.error) || `HTTP ${r.status}`);
  }
  return data;
}

/* ---------------------------------------------------------------- models */
function modelState() {
  const m = state.models || {};
  const errors = m.errors || {};
  return {
    ready: !!m.ready,
    errors,
    ours: m.ours || {},
    gs: m.gs || {},
    oursErr: errors.ours || '',
    gsErr: errors.gs || '',
  };
}

function renderModels() {
  const m = modelState();
  els.modelbar.textContent = '';
  const chip = (cls, label, meta, title) => {
    const c = h('span', 'model-chip ' + cls);
    c.title = title || '';
    c.appendChild(h('i', 'dot'));
    c.appendChild(h('b', '', label));
    c.appendChild(document.createTextNode(meta));
    els.modelbar.appendChild(c);
  };
  if (m.oursErr) chip('error', '咱的模型', '加载失败', m.oursErr);
  else if (m.ready) chip('ready', '咱的模型', ' · 就绪', m.ours.checkpoint || '');
  else chip('loading', '咱的模型', ' · 加载中', '后台加载 compactStruct 权重');
  if (m.gsErr) chip('error', 'GlyphStudio', '加载失败', m.gsErr);
  else if (m.ready) chip('ready', 'GlyphStudio', ' · ensemble', m.gs.ids_dir || '');
  else chip('loading', 'GlyphStudio', ' · 加载中', '后台加载 GlyphStudio 双模型');
  if (state.stats.predicted != null) {
    chip('', '已预测', ` ${fmt(state.stats.predicted)} 条`, '缓存的预测条数');
  }
  if (!m.ready && !m.oursErr && !m.gsErr) {
    setTimeout(() => { if (!modelState().ready) refreshBootstrap(); }, 2400);
  }
}

async function refreshBootstrap() {
  try {
    const data = await jsonFetch('/api/bootstrap');
    state.stats = data.stats || {};
    state.models = state.stats.models || {};
    renderModels();
    renderStats();
  } catch { /* 静默 */ }
}

/* ---------------------------------------------------------------- stats */
function renderStats() {
  const s = state.stats || {};
  const total = s.total || 0;
  const done = s.annotated || 0;
  const pct = total ? (done / total) * 100 : 0;
  els.bar.style.width = Math.min(100, pct).toFixed(2) + '%';
  els.progressText.textContent = `单字标注 ${fmt(done)} / ${fmt(total)}`;
  els.miniStats.textContent = '';
  const add = (label, value) => {
    const span = h('span');
    span.append(document.createTextNode(label + ' '));
    span.appendChild(h('b', '', fmt(value)));
    els.miniStats.appendChild(span);
  };
  add('GHZH 辅助', s.ghzh);
  add('有码位', s.coded);
  add('无码位', s.uncoded);
  add('I 组', s.group_i);
  add('J 组', s.group_j);
  const links = s.links || {};
  if (els.gotoCount) els.gotoCount.textContent = fmt((links.hz || 0) + (links.extra || 0));
  if (els.gotoBtn) {
    els.gotoBtn.title = `已准备 ${fmt(links.hz || 0)} 条 Hanzihai→U/W、` +
      `${fmt(links.z || 0)} 条 Z→Hanzihai、${fmt(links.extra || 0)} 条人工指定 goto`;
  }
}

/* ---------------------------------------------------------------- current item */
function glyphUrl(ziid) {
  return '/glyph/' + encodeURIComponent(ziid) + '.png?v=20261126d';
}

async function loadCurrent() {
  const seq = ++state.loadSeq;
  state.predictSeq += 1;
  state.linkSeq += 1;
  state.predicting = false;
  banner('');
  const params = new URLSearchParams({
    offset: String(state.offset),
    limit: '1',
    q: state.q,
    filter: state.filter,
  });
  try {
    const data = await jsonFetch('/api/items?' + params.toString());
    if (seq !== state.loadSeq) return;
    state.total = data.total || 0;
    state.offset = data.offset || 0;
    state.stats = data.stats || state.stats;
    state.models = state.stats.models || state.models;
    state.item = (data.items || [])[0] || null;
    renderModels();
    renderStats();
    renderCurrent();
    if (state.item && (data.pending || []).includes(state.item.ziid)) {
      predictCurrent(state.item.ziid);
    }
  } catch (e) {
    if (seq !== state.loadSeq) return;
    state.item = null;
    renderCurrent();
    banner('加载失败：' + String(e.message || e), true);
  }
}

function renderCurrent() {
  const item = state.item;
  els.focus.textContent = '';
  if (!item) {
    els.empty.hidden = false;
    els.empty.textContent = '';
    els.empty.appendChild(h('b', '', '没有匹配的条目'));
    els.empty.appendChild(document.createTextNode('换个条目号、ZIID、码位或筛选条件试试。'));
    renderPager();
    renderResult();
    return;
  }
  els.empty.hidden = true;

  const card = h('article', 'focus-card' + (item.annotation ? ' done' : ''));
  card.dataset.ziid = item.ziid;

  const top = h('div', 'focus-top');
  const idBox = h('div');
  idBox.appendChild(h('div', 'focus-kicker', 'HANZIHAI ENTRY · IDS'));
  idBox.appendChild(h('div', 'focus-ziid', item.ziid));
  const sub = h('div', 'focus-sub');
  sub.append(document.createTextNode('书内第 '));
  sub.appendChild(h('b', '', fmt(item.entry)));
  sub.appendChild(document.createTextNode(` 条 · ${item.group} 组 · 页 ${item.page} · ${item.col} 栏第 ${item.seq} 位`));
  idBox.appendChild(sub);
  top.appendChild(idBox);

  const badges = h('div', 'focus-badges');
  if (item.annotation) badges.appendChild(h('span', 'badge done', '单字已标'));
  else if (item.ghzh) badges.appendChild(h('span', 'badge aux', 'GHZH 辅助'));
  else badges.appendChild(h('span', 'badge', '未标注'));
  if (item.link && item.link.target) {
    badges.appendChild(h('span', 'badge goto', `goto ${item.link.target.ziid}`));
  }
  top.appendChild(badges);
  card.appendChild(top);

  const main = h('div', 'focus-main');
  const glyph = h('div', 'focus-glyph');
  const img = h('img');
  img.src = glyphUrl(item.ziid);
  img.alt = item.ziid;
  img.addEventListener('error', () => { glyph.textContent = '字形不可用'; });
  glyph.appendChild(img);
  main.appendChild(glyph);

  const side = h('div', 'focus-side');
  const attrs = h('dl', 'focus-attrs');
  const add = (k, v, cls) => {
    attrs.appendChild(h('dt', '', k));
    const dd = h('dd', cls || '', v || '—');
    attrs.appendChild(dd);
    return dd;
  };
  add('页码', item.page + ' 页');
  add('位置', item.col + ' 栏 · 第 ' + item.seq + ' 位');
  add('部首', item.radical || '—');
  add('笔画', item.strokes ? item.strokes + ' 画' : '—');
  const code = add('Unicode', item.code ? 'U+' + item.code : '—', 'mono');
  if (item.code) {
    code.textContent = '';
    const a = h('a', '', 'U+' + item.code);
    a.href = 'https://www.unicode.org/cgi-bin/GetUnihanData.pl?codepoint=' + encodeURIComponent(item.code);
    a.target = '_blank';
    a.rel = 'noreferrer';
    code.appendChild(a);
  }
  add('ZIID', item.ziid, 'mono');
  side.appendChild(attrs);

  if (item.ghzh && !item.annotation) {
    const aux = h('div', 'ghzh-ref');
    aux.appendChild(h('span', 'aux-tag', 'GHZH 辅助'));
    const txt = h('span', 'aux-text');
    txt.appendChild(idsNode(item.ghzh.ids));
    aux.appendChild(txt);
    const fill = h('button', 'btn tiny', '填入');
    fill.type = 'button';
    fill.addEventListener('click', () => {
      const input = $('focus-input');
      if (!input) return;
      input.value = item.ghzh.ids || '';
      input.focus();
      setHint('已填入 GHZH 辅助值；保存后算单字标注。', 'warn');
    });
    aux.appendChild(fill);
    side.appendChild(aux);
  }
  if (item.annotation) {
    const ann = h('div', 'single-ref');
    ann.appendChild(h('span', 'single-tag', '单字标注'));
    const txt = h('span', 'single-text');
    txt.appendChild(idsNode(item.annotation.ids));
    ann.appendChild(txt);
    side.appendChild(ann);
  }
  main.appendChild(side);

  const upper = h('div', 'focus-upper');
  upper.appendChild(main);
  const modelWrap = h('div', 'focus-model-wrap');
  const candHead = h('div', 'focus-section-title');
  candHead.append(document.createTextNode('模型候选'));
  candHead.appendChild(h('small', '', '点候选填入下方单字标注'));
  modelWrap.appendChild(candHead);
  const cols = h('div', 'model-cols');
  cols.appendChild(modelColumn(item, 'ours'));
  cols.appendChild(modelColumn(item, 'gs'));
  modelWrap.appendChild(cols);
  upper.appendChild(modelWrap);
  card.appendChild(upper);

  const editor = h('div', 'focus-editor');
  // 标题行：左边「单字标注」，右边是状态提示（goto 已就绪等）
  const head = h('div', 'focus-editor-head');
  const label = h('label', '', '单字标注');
  head.appendChild(label);
  const hint = h('div', 'focus-hint');
  head.appendChild(hint);
  editor.appendChild(head);
  const row = h('div', 'focus-editor-row');
  const input = h('input');
  input.id = 'focus-input';
  input.type = 'text';
  input.spellcheck = false;
  input.placeholder = '例：⿰亻⿱屮虫，回车保存';
  if (item.annotation) input.value = item.annotation.ids || '';
  else if (item.ghzh) input.value = item.ghzh.ids || '';
  row.appendChild(input);
  const actions = h('div', 'focus-actions');
  const save = h('button', 'btn dark', '保存');
  save.type = 'button';
  const saveNext = h('button', 'btn ghost', '保存并下一条 →');
  saveNext.type = 'button';
  const clear = h('button', 'btn ghost', '清除');
  clear.type = 'button';
  actions.append(save, saveNext, clear);
  row.appendChild(actions);
  editor.appendChild(row);
  if (item.annotation) {
    const src = SOURCE_LABEL[item.annotation.source] || item.annotation.source || '本地标注';
    hint.textContent = `已保存（${src}）：` + (item.annotation.saved_at || '').replace('T', ' ').slice(0, 16);
  } else if (item.ghzh) {
    hint.textContent = '已按 GHZH 辅助填入单字标注；可直接保存或改。';
  } else if ((item.ours || [])[0] && (item.gs || [])[0]
      && (item.ours[0] === item.gs[0]
        || (item.ours_lv1 && item.gs_lv1 && item.ours_lv1 === item.gs_lv1))) {
    input.value = item.ours[0];
    hint.textContent = item.ours[0] === item.gs[0]
      ? '两模型 top-1 一致，已预填；可改。'
      : '两模型 top-1 的 lv1 一致，已预填；可改。';
  } else {
    hint.textContent = '点候选或自己写一条 IDS。';
    // 本地 lv1 折叠不完全等于服务端；top-1 原始写法不同的时候，
    // 再用服务端 lv1 兜底确认一次，一致就自动填入。
    const o = (item.ours || [])[0];
    const g = (item.gs || [])[0];
    if (o && g && o !== g) {
      const curZiid = item.ziid;
      jsonFetch('/api/lv1', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ ids: [o, g] }),
      }).then((data) => {
        if (!state.item || state.item.ziid !== curZiid) return;
        if (input.value.trim()) return;
        if (data.lv1?.[o] && data.lv1[o] === data.lv1[g]) {
          input.value = o;
          hint.textContent = '两模型 top-1 的 lv1 一致（服务端），已预填；可改。';
          setTimeout(() => autoSavePrefilled(item, input), 0);
        }
      }).catch(() => {});
    }
    // 预测 / lv1 服务还没就绪时，这一屏就填不上；隔一会儿自动重取同一条（最多两次），
    // 省得手动「左键 + 右键」把它催出来。
    if (!item.annotation) {
      const key = item.ziid;
      if (state.pfKey !== key) { state.pfKey = key; state.pfN = 0; }
      if ((state.pfN || 0) < 2) {
        state.pfN = (state.pfN || 0) + 1;
        setTimeout(() => {
          const el = document.querySelector('#focus-input');
          if (state.item && state.item.ziid === key && (!el || !el.value.trim())) loadCurrent();
        }, 1200 * state.pfN);
      }
    }
  }
  card.appendChild(editor);
  if (!item.annotation) {
    setTimeout(() => autoSavePrefilled(item, input), 120);
  }

  card.appendChild(linkSection(item));

  const nav = h('div', 'focus-nav');
  const prev = h('button', 'btn ghost', '← 上一条');
  prev.type = 'button';
  prev.disabled = state.offset <= 0 && state.history.length === 0 && !(item.entry > 1);
  prev.addEventListener('click', () => go(-1));
  const next = h('button', 'btn ghost', '下一条 →');
  next.type = 'button';
  next.disabled = state.offset >= state.total - 1;
  next.addEventListener('click', () => go(1));
  nav.append(prev);
  if (state.lastSaved && state.lastSaved.ziid !== item.ziid) {
    const recent = h('button', 'btn ghost recent-jump', `刚标注 ${state.lastSaved.ziid}`);
    recent.type = 'button';
    recent.title = state.lastSaved.ids || '';
    recent.addEventListener('click', () => gotoZiid(state.lastSaved.ziid));
    nav.appendChild(recent);
  }
  nav.appendChild(next);
  card.appendChild(nav);

  save.addEventListener('click', () => saveCurrent(false));
  saveNext.addEventListener('click', () => saveCurrent(true));
  clear.addEventListener('click', clearCurrent);
  input.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.isComposing) { e.preventDefault(); saveCurrent(false); }
  });

  els.focus.appendChild(card);
  renderPager();
  renderResult();
}

function modelColumn(item, kind) {
  const block = h('section', 'model-panel ' + kind);
  const title = h('div', 'model-panel-title');
  title.appendChild(h('i', 'dot ' + kind));
  title.appendChild(h('b', '', kind === 'ours' ? '咱的模型' : 'GlyphStudio'));
  title.appendChild(h('em', '', kind === 'ours'
    ? (state.models.ours?.checkpoint || 'compactStruct').split(/[\\/]/).pop()
    : 'ensemble'));
  block.appendChild(title);

  const list = h('div', 'cand-list-full');
  const arr = (kind === 'ours' ? item.ours : item.gs) || [];
  if (!item.predicted) {
    list.appendChild(h('div', 'none', item.predError ? '预测失败' : '等待模型…'));
  } else if (!arr.length) {
    list.appendChild(h('div', 'none', '无候选'));
  } else {
    arr.slice(0, 5).forEach((ids, i) => {
      const btn = h('button', 'cand-full' + (i === 0 ? ' top' : ''));
      btn.type = 'button';
      btn.appendChild(h('span', 'rank', String(i + 1)));
      const txt = h('span', 'ids-text');
      txt.appendChild(idsNode(ids));
      btn.appendChild(txt);
      btn.addEventListener('click', () => {
        const input = $('focus-input');
        if (!input) return;
        input.value = ids;
        input.focus();
        list.querySelectorAll('.cand-full.selected').forEach((b) => b.classList.remove('selected'));
        btn.classList.add('selected');
        setHint(`已选${kind === 'ours' ? '咱的模型' : ' GlyphStudio'}第 ${i + 1} 名，回车保存。`, '');
      });
      list.appendChild(btn);
    });
  }
  block.appendChild(list);
  return block;
}

function setHint(text, cls) {
  const el = els.focus.querySelector('.focus-hint');
  if (!el) return;
  el.textContent = text || '';
  el.className = 'focus-hint' + (cls ? ' ' + cls : '');
}

async function predictCurrent(ziid) {
  if (state.predicting) return;
  state.predicting = true;
  const seq = ++state.predictSeq;
  if (!modelState().ready) banner('第一次预测要先加载两个模型（约十几秒），之后单条很快。');
  try {
    const data = await jsonFetch('/api/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ ziids: [ziid] }),
    });
    if (seq !== state.predictSeq || !state.item || state.item.ziid !== ziid) return;
    const p = (data.predictions || {})[ziid] || { ours: [], gs: [] };
    state.item.ours = p.ours || [];
    state.item.gs = p.gs || [];
    state.item.predicted = true;
    state.item.predError = '';
    if (data.stats) {
      state.stats = data.stats;
      state.models = data.stats.models || state.models;
    }
    renderModels();
    renderStats();
    renderCurrent();
    const errors = Object.values(data.errors || {}).join('；');
    if (errors) banner('部分预测失败：' + errors, true);
  } catch (e) {
    if (seq !== state.predictSeq || !state.item || state.item.ziid !== ziid) return;
    state.item.predError = String(e.message || e);
    banner('预测失败：' + state.item.predError, true);
    renderCurrent();
  } finally {
    if (seq === state.predictSeq) state.predicting = false;
  }
}

async function pollLink(ziid) {
  const seq = ++state.linkSeq;
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  for (let i = 0; i < 80; i++) {
    await sleep(i === 0 ? 80 : 250);
    if (seq !== state.linkSeq) return;
    if (!state.item || state.item.ziid !== ziid) return;
    try {
      const data = await jsonFetch('/api/link/' + encodeURIComponent(ziid));
      if (seq !== state.linkSeq || !state.item || state.item.ziid !== ziid) return;
      if (data.link) {
        state.item.link = data.link;
        state.item.linking = false;
        renderCurrent();
        const target = data.link.target?.ziid;
        setHint(`goto 已就绪${target ? '：' + target : ''}`, 'ok');
        refreshBootstrap();
        return;
      }
      if (!data.pending) {
        state.item.linking = false;
        renderCurrent();
        return;
      }
    } catch {
      // 继续等后台队列
    }
  }
  if (state.item?.ziid === ziid) {
    state.item.linking = false;
    renderCurrent();
    setHint('goto 后台仍在计算，稍后刷新即可。', 'warn');
  }
}

async function autoSavePrefilled(item, input) {
  if (!item || item.annotation || !item.ziid) return;
  if (state.autoSaving.has(item.ziid)) return;
  if (!state.item || state.item.ziid !== item.ziid) return;
  const ids = (input.value || '').trim();
  if (!ids) return;
  state.autoSaving.add(item.ziid);
  const hadGhzh = !!item.ghzh;
  try {
    const data = await jsonFetch('/api/annotate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ ziid: item.ziid, ids }),
    });
    item.annotation = data.row;
    item.ghzh = null;
    item.link = null;
    item.linking = true;
    if (data.stats) {
      state.stats = data.stats;
      state.stats.models = state.models;
      renderStats();
    }
    const leaves = state.filter === 'todo' || (state.filter === 'ghzh' && hadGhzh);
    if (leaves) {
      state.pendingNextAdjust = true;
      state.total = Math.max(0, state.total - 1);
    }
    if (state.item?.ziid === item.ziid) {
      renderCurrent();
      setHint('已自动保存预填值；看着没问题可直接下一条。', 'ok');
      pollLink(item.ziid);
    }
  } catch (e) {
    if (state.item?.ziid === item.ziid) {
      setHint('预填值自动保存失败：' + String(e.message || e), 'err');
    }
  } finally {
    state.autoSaving.delete(item.ziid);
  }
}

async function saveCurrent(advance) {
  const item = state.item;
  if (!item) return;
  const hadAnnotation = !!item.annotation;
  const hadGhzh = !!item.ghzh;
  const input = $('focus-input');
  const ids = (input?.value || '').trim();
  if (!ids) { setHint('先点一个候选或写一条 IDS。', 'warn'); input?.focus(); return; }
  const btn = els.focus.querySelector('.focus-actions .btn.dark');
  if (btn) { btn.disabled = true; btn.textContent = '保存中…'; }
  try {
    const data = await jsonFetch('/api/annotate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ ziid: item.ziid, ids }),
    });
    item.annotation = data.row;
    item.ghzh = null;
    item.link = data.link || null;
    item.linking = !!(data.linking && !data.link);
    state.lastSaved = { ziid: item.ziid, entry: item.entry, ids };
    try { localStorage.setItem('hanzihai_last_saved', JSON.stringify(state.lastSaved)); } catch { /* ignore */ }
    if (data.stats) { state.stats = data.stats; state.stats.models = state.models; renderStats(); }
    const src = SOURCE_LABEL[data.row?.source] || data.row?.source || '';
    const goto = item.linking ? ' · goto 后台计算中' : (data.link?.target?.ziid ? ` · goto ${data.link.target.ziid}` : '');
    // 当前筛选里这条会被移走（未标 → 已标，或有总表 → 已标）。
    const leaves = (!hadAnnotation && state.filter === 'todo')
      || (!hadAnnotation && state.filter === 'ghzh' && hadGhzh);
    toast(`已保存 ${item.ziid}${goto}`);
    if (advance) {
      if (leaves || state.pendingNextAdjust) {
        pushHistory();
        state.pendingNextAdjust = false;
        loadCurrent();   // 同一个 offset 现在正好是下一条
      } else {
        go(1);
      }
    } else {
      if (leaves) {
        state.pendingNextAdjust = true;
        state.total = Math.max(0, state.total - 1);
      }
      renderCurrent();
      setHint((data.warning ? '已保存，但' + data.warning : `已保存${src ? '（' + src + '）' : ''}`) + goto,
        data.warning ? 'warn' : 'ok');
      if (item.linking) pollLink(item.ziid);
    }
  } catch (e) {
    setHint('保存失败：' + String(e.message || e), 'err');
    if (btn) { btn.disabled = false; btn.textContent = '保存'; }
  }
}

async function clearCurrent() {
  const item = state.item;
  if (!item) return;
  if (!item.annotation) {
    const input = $('focus-input');
    if (input) input.value = '';
    setHint('输入框已清空；没有已保存的单字标注。', '');
    return;
  }
  try {
    const data = await jsonFetch('/api/annotate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ ziid: item.ziid, ids: '' }),
    });
    item.annotation = null;
    item.ghzh = null;
    item.link = null;
    item.linking = false;
    if (data.stats) { state.stats = data.stats; state.stats.models = state.models; renderStats(); }
    toast('已清除 ' + item.ziid);
    if (state.filter === 'annotated') loadCurrent();
    else { renderCurrent(); setHint('已清除这一条的单字标注。', 'ok'); }
  } catch (e) {
    setHint('清除失败：' + String(e.message || e), 'err');
  }
}

/* ---------------------------------------------------------------- navigation */
function pushHistory() {
  if (!state.item) return;
  const top = state.history[state.history.length - 1];
  if (top && top.ziid === state.item.ziid) return;
  state.history.push({
    ziid: state.item.ziid,
    offset: state.offset,
    filter: state.filter,
    q: state.q,
  });
  if (state.history.length > 120) state.history.shift();
}

async function restoreHistory(h) {
  // 按 ziid 回，不按旧 offset/filter：刚保存的那条已经不在「未标注」里，
  // 用旧 offset 会落到下一条上。
  try {
    const data = await jsonFetch('/api/locate?q=' + encodeURIComponent(h.ziid));
    if (data.index == null) return;
    state.q = '';
    state.filter = 'all';
    state.offset = data.index;
    els.q.value = '';
    state.pendingNextAdjust = false;
    els.filters.querySelectorAll('button').forEach((b) => {
      b.classList.toggle('on', b.dataset.filter === 'all');
    });
    await loadCurrent();
  } catch {
    // ignore
  }
}

async function setSourceLink(item, source, action) {
  try {
    const r = await fetch('/api/source-link', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ ziid: item.ziid, source, action }),
    });
    const data = await r.json();
    if (!data.ok) throw new Error(data.error || 'failed');
    setHint(action === 'link' ? `已把 ${source} 改挂到 ${item.ziid}` : `已取消 ${source} 的汇入`, 'ok');
    await loadCurrent();
  } catch (e) {
    setHint('操作失败：' + (e.message || e), 'err');
  }
}

async function setZExclude(item, slot, action) {
  try {
    const r = await fetch('/api/z-exclude', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ ziid: item.ziid, slot, action }),
    });
    const data = await r.json();
    if (!data.ok) throw new Error(data.error || 'failed');
    item.link = data.link;
    renderCurrent();
    setHint(action === 'exclude' ? `已否决页位 ${slot}` : `已恢复页位 ${slot}`, 'ok');
  } catch (e) {
    setHint('操作失败：' + (e.message || e), 'err');
  }
}
async function openEntry(entry) {
  try {
    const data = await jsonFetch('/api/locate?q=' + encodeURIComponent(String(entry)));
    if (data.index == null) return;
    state.q = '';
    state.filter = 'all';
    state.offset = data.index;
    els.q.value = '';
    state.pendingNextAdjust = false;
    els.filters.querySelectorAll('button').forEach((b) => {
      b.classList.toggle('on', b.dataset.filter === 'all');
    });
    await loadCurrent();
    window.scrollTo({ top: 0, behavior: 'smooth' });
  } catch { /* ignore */ }
}

function go(delta) {
  if (delta < 0) {
    // 左箭头就是 -1：优先在当前筛选里退一条；已经在第 1 条时退到书内上一条。
    // （不再回退“看过的条目”历史——跳转之后那样会落到很远的地方。）
    if (state.offset > 0) {
      state.offset -= 1;
      loadCurrent();
      window.scrollTo({ top: 0, behavior: 'smooth' });
      return;
    }
    // 刷新后停在某个筛选的第 1 条时，左键回到书内上一条：
    // 例如当前 343（未标注第 1 条）→ 342。
    if (state.item && state.item.entry > 1) {
      openEntry(state.item.entry - 1);
    }
    return;
  }
  pushHistory();
  if (state.pendingNextAdjust) {
    // 在「未标注」里保存后，当前条已从筛选结果消失；同 offset 就是下一条。
    state.pendingNextAdjust = false;
    loadCurrent();
    window.scrollTo({ top: 0, behavior: 'smooth' });
    return;
  }
  const next = state.offset + delta;
  if (next < 0 || next >= state.total) return;
  state.offset = next;
  loadCurrent();
  window.scrollTo({ top: 0, behavior: 'smooth' });
}

async function gotoZiid(ziid) {
  try {
    const data = await jsonFetch('/api/locate?q=' + encodeURIComponent(ziid));
    if (data.index == null) { toast('找不到 ' + ziid, true); return; }
    pushHistory();
    state.q = '';
    els.q.value = '';
    state.filter = 'all';
    state.pendingNextAdjust = false;
    els.filters.querySelectorAll('button').forEach((b) => b.classList.toggle('on', b.dataset.filter === 'all'));
    state.offset = data.index;
    await loadCurrent();
    window.scrollTo({ top: 0, behavior: 'smooth' });
  } catch (e) {
    toast('定位失败：' + String(e.message || e), true);
  }
}

function renderPager() {
  const totalAll = state.stats.total || 102434;
  const entry = state.item ? state.item.entry : 0;
  els.pager.hidden = false;
  els.pageText.textContent = entry ? `第 ${fmt(entry)} / ${fmt(totalAll)} 条` : '';
  // 这个输入框是「当前筛选里的第几条」，不是书内条目号；书内跳转用顶部跳转框。
  els.pageInput.max = String(Math.max(1, state.total));
  els.pageInput.value = String(state.total ? state.offset + 1 : 0);
  els.prev.disabled = state.offset <= 0 && state.history.length === 0 &&
    !(state.item && state.item.entry > 1);
  els.next.disabled = state.offset >= state.total - 1;
  els.pageInfo.textContent = `筛选：${FILTER_LABEL[state.filter] || state.filter} · 当前筛选 ${fmt(state.total)} 条`;
}

function renderResult() {
  els.result.textContent = '';
  if (!state.item) { els.result.textContent = '没有匹配的条目'; return; }
  const totalAll = state.stats.total || 102434;
  els.result.appendChild(document.createTextNode('当前条目 '));
  els.result.appendChild(h('b', '', `${fmt(state.item.entry)} / ${fmt(totalAll)}`));
  els.result.appendChild(document.createTextNode(` · ${FILTER_LABEL[state.filter] || state.filter} ${fmt(state.total)} 条`));
  if (state.q) els.result.appendChild(document.createTextNode(` · 检索「${state.q}」`));
}

/* ---------------------------------------------------------------- link section */
function glyphFor(ziid) {
  const z = String(ziid || '').toUpperCase();
  if (z.startsWith('ZI') || z.startsWith('ZJ')) return glyphUrl(z);
  return '/sprite/' + encodeURIComponent(z) + '.png?v=20261126b';
}

function imageTile(ziid, size = 72) {
  const fig = h('figure', 'goto-img');
  fig.style.width = size + 'px';
  const img = h('img');
  img.src = glyphFor(ziid);
  img.alt = ziid;
  img.loading = 'lazy';
  img.addEventListener('error', () => {
    fig.classList.add('missing');
    img.remove();
  });
  fig.appendChild(img);
  fig.appendChild(h('figcaption', '', ziid));
  return fig;
}

function gotoPair(s, d) {
  const wrap = h('span', 'goto-pair');
  wrap.appendChild(imageTile(s));
  wrap.appendChild(h('span', 'goto-arrow', '→'));
  wrap.appendChild(imageTile(d));
  return wrap;
}

function linkSection(item) {
  const box = h('details', 'link-box');
  box.open = true;
  const sum = h('summary', 'link-summary');
  sum.append(document.createTextNode('goto 联动'));
  const link = item.link;
  const target = link && link.target;
  if (target) {
    sum.append(document.createTextNode(` · ${item.ziid} → ${target.ziid}`));
  } else if (item.linking) {
    sum.append(document.createTextNode(' · 计算中…'));
  } else if (item.annotation || item.ghzh) {
    sum.append(document.createTextNode(' · 暂无匹配'));
  } else {
    sum.append(document.createTextNode(' · 保存单字标注后准备'));
  }
  if (link) {
    const zs = link.z_sources || [];
    if (zs.length) sum.append(document.createTextNode(` · Z页位 ${zs.length}`));
    if (link.lv1) sum.append(document.createTextNode(` · lv1 ${link.lv1}`));
  }
  box.appendChild(sum);

  const body = h('div', 'link-body');
  if (!item.annotation && !item.ghzh) {
    body.appendChild(h('div', 'link-none', '保存单字标注后自动转 lv1/lv2，匹配 U/W 并准备 goto。'));
    box.appendChild(body);
    return box;
  }
  if (!link) {
    body.appendChild(h('div', 'link-none', item.linking
      ? 'goto 后台计算中…（lv 服务慢时用本地折叠兜底）'
      : (item.ghzh ? 'GHZH 辅助已导入，但还没有联动结果。' : '这条还没有联动结果；保存一次或点「重新匹配」。')));
    box.appendChild(body);
    return box;
  }
  if (!item.annotation && item.ghzh) {
    const note = h('div', 'link-none');
    note.append(document.createTextNode('GHZH 辅助：'));
    note.appendChild(idsNode(item.ghzh.ids));
    note.append(document.createTextNode('。定稿单字标注后会覆盖它。'));
    body.appendChild(note);
  }

  const lvRow = h('div', 'link-row');
  lvRow.append(document.createTextNode('lv1 '));
  lvRow.appendChild(h('code', '', link.lv1 || '—'));
  lvRow.append(document.createTextNode(' · lv2 '));
  lvRow.appendChild(h('code', '', link.lv2 || '—'));
  body.appendChild(lvRow);

  if (target) {
    const row = h('div', 'link-row');
    row.append(document.createTextNode(`Hanzihai → ${target.kind} `));
    row.appendChild(h('b', '', target.ziid));
    if (target.z) row.appendChild(document.createTextNode(`（${target.z}）`));
    row.appendChild(h('span', '', ` · by ${target.by}`));
    body.appendChild(row);
  } else {
    body.appendChild(h('div', 'link-row', '没有唯一的 U/W 匹配：' +
      (link.ambiguous && link.ambiguous.length ? `${link.ambiguous.length} 个同写法候选，暂不接。` : 'ids 库里没有同写法。')));
  }

  const zsAll = link.z_sources || [];
  const zs = link.z_preview || zsAll;
  const slotChip = (s) => {
    const wrap = h('span', 'goto-slot');
    wrap.appendChild(gotoPair(s, item.ziid));
    const x = h('button', 'btn ghost slot-x', '✕');
    x.type = 'button';
    x.title = '不挂这个页位（记进 link_overrides.json 的 z_exclude）';
    x.addEventListener('click', (ev) => { ev.preventDefault(); setZExclude(item, s, 'exclude'); });
    wrap.appendChild(x);
    return wrap;
  };

  // 所有组一起列（同一行，按组打标签），每项都带雪碧图
  const others = link.other_sources || [];
  const groups = new Map();
  const pushGroup = (g, chip) => {
    if (!groups.has(g)) groups.set(g, []);
    groups.get(g).push(chip);
  };

  const thumb = (z) => {
    const im = h('img', 'src-thumb');
    im.src = glyphFor(z);
    im.alt = z;
    im.title = z;
    im.addEventListener('error', () => { im.style.display = 'none'; });
    return im;
  };

  for (const s of zs) {
    const chip = h('span', 'src-chip z');
    chip.appendChild(thumb(s));
    chip.appendChild(h('span', 'src-arrow', '→'));
    chip.appendChild(thumb(item.ziid));
    chip.appendChild(h('span', 'src-code', s));
    const x = h('button', 'btn ghost slot-x', '✕');
    x.type = 'button';
    x.title = '不挂这个页位（记进 link_overrides.json 的 z_exclude）';
    x.addEventListener('click', (ev) => { ev.preventDefault(); setZExclude(item, s, 'exclude'); });
    chip.appendChild(x);
    pushGroup('Z', chip);
  }
  for (const o of others.slice(0, 20)) {
    const wrap = h('span', 'src-wrap');
    const b = h('button', 'src-chip' + (o.linked ? ' on' : ''));
    b.type = 'button';
    b.title = o.linked
      ? `${o.s} 已汇入本条目（点一下取消汇入）`
      : `${o.s} 现在汇入 ${o.d}，点击改挂到本条目 ${item.ziid}`;
    b.appendChild(thumb(o.s));
    b.appendChild(h('span', 'src-code', o.s));
    if (!o.linked) b.appendChild(h('span', 'goto-more', `→${o.d}`));
    b.addEventListener('click', async (ev) => {
      ev.preventDefault();
      await setSourceLink(item, o.s, o.linked ? 'unlink' : 'link');
    });
    wrap.appendChild(b);
    const x = h('button', 'btn ghost slot-x', '✕');
    x.type = 'button';
    x.title = '不认这个来源（记进 link_overrides.json 的 source_exclude）';
    x.addEventListener('click', async (ev) => {
      ev.preventDefault();
      ev.stopPropagation();
      await setSourceLink(item, o.s, 'exclude');
    });
    wrap.appendChild(x);
    pushGroup(o.group, wrap);
  }
  const order = ['Z', 'U', 'V', 'W', 'T', 'N', 'P'];
  const keys = [...groups.keys()].sort((a, b) => {
    const ia = order.indexOf(a), ib = order.indexOf(b);
    return (ia < 0 ? 99 : ia) - (ib < 0 ? 99 : ib);
  });
  const allRow = h('div', 'link-row src-row');
  for (const g of keys) {
    allRow.appendChild(h('span', 'group-tag', `${g} 组`));
    for (const chip of groups.get(g)) allRow.appendChild(chip);
  }
  body.appendChild(allRow);

  if (link.lv_error) body.appendChild(h('div', 'link-row', 'lv 查询失败：' + link.lv_error));

  const zx = link.z_excluded || [];
  const ox = link.other_excluded || [];
  if (zx.length || ox.length) {
    const row = h('div', 'link-row');
    row.append(document.createTextNode('已否决：'));
    for (const s of zx) {
      const b = h('button', 'btn ghost slot-x', s + ' ↺');
      b.type = 'button';
      b.title = '恢复这个页位';
      b.addEventListener('click', () => setZExclude(item, s, 'restore'));
      row.appendChild(b);
    }
    for (const s of ox) {
      const b = h('button', 'btn ghost slot-x', s + ' ↺');
      b.type = 'button';
      b.title = '恢复这个来源';
      b.addEventListener('click', () => setSourceLink(item, s, 'restore'));
      row.appendChild(b);
    }
    body.appendChild(row);
  }

  const actions = h('div', 'link-actions');
  if (target) {
    const copyHz = h('button', 'btn ghost', '复制 Hanzihai goto');
    copyHz.type = 'button';
    copyHz.addEventListener('click', () => copyText(`${item.ziid}\t${target.ziid}`));
    actions.appendChild(copyHz);
  }
  if (zsAll.length) {
    const copyZ = h('button', 'btn ghost', `复制 Z goto（${zsAll.length}）`);
    copyZ.type = 'button';
    copyZ.addEventListener('click', () => copyText(zsAll.map((s) => `${s}\t${item.ziid}`).join('\n')));
    actions.appendChild(copyZ);
  }
  const view = h('button', 'btn ghost', '看全部 goto');
  view.type = 'button';
  view.addEventListener('click', openGoto);
  actions.appendChild(view);
  body.appendChild(actions);
  box.appendChild(body);
  return box;
}

/* ---------------------------------------------------------------- goto modal */
async function openGoto() {
  els.gotoModal.hidden = false;
  els.gotoSummary.textContent = '正在读取 goto 预览…';
  els.gotoBody.textContent = '';
  try {
    const data = await jsonFetch('/api/goto');
    const counts = data.counts || {};
    els.gotoSummary.textContent = `已准备 ${fmt(counts.hz)} 条 Hanzihai→U/W，${fmt(counts.z)} 条 Z0–ZH→Hanzihai，${fmt(counts.extra)} 条人工指定；共 ${fmt(counts.entries)} 条标注已联动。逐条标注优先于 GHZH 总表。`;
    const hz = data.hz || [];
    const z = data.z || [];
    const extra = data.extra || [];
    const section = (title, rows, empty) => {
      const h3 = h('h3');
      h3.append(document.createTextNode(title));
      h3.appendChild(h('span', '', ` · ${rows.length} 列${rows.length > 80 ? '（显示前 80）' : ''}`));
      els.gotoBody.appendChild(h3);
      if (!rows.length) {
        els.gotoBody.appendChild(h('div', 'goto-empty', empty));
        return;
      }
      const strip = h('div', 'goto-strip');
      for (const r of rows.slice(0, 80)) {
        const col = h('div', 'goto-col');
        col.appendChild(gotoPair(r.s, r.d));
        col.appendChild(h('div', 'goto-col-ids', r.s || ''));
        col.appendChild(h('div', 'goto-col-ids', '→ ' + (r.d || '')));
        strip.appendChild(col);
      }
      els.gotoBody.appendChild(strip);
    };
    section('Hanzihai → U/W', hz, '还没有可接的 U/W。');
    section('Z0–ZH → Hanzihai', z, '还没有旧页位匹配。');
    section('人工指定', extra, 'link_overrides.json 里还没有人工指定行。');
  } catch (e) {
    els.gotoSummary.textContent = '读取失败：' + String(e.message || e);
  }
}

async function copyText(text) {
  if (!text) { toast('没有可复制的内容', true); return; }
  try {
    await navigator.clipboard.writeText(text);
    toast('已复制：' + text);
  } catch {
    toast('复制失败，请手动选择', true);
  }
}

/* ---------------------------------------------------------------- events */
els.filters.addEventListener('click', (e) => {
  const btn = e.target.closest('button[data-filter]');
  if (!btn) return;
  pushHistory();
  state.filter = btn.dataset.filter;
  state.offset = 0;
  state.pendingNextAdjust = false;
  els.filters.querySelectorAll('button').forEach((b) => b.classList.toggle('on', b === btn));
  loadCurrent();
  window.scrollTo({ top: 0, behavior: 'smooth' });
});

els.q.addEventListener('input', () => {
  clearTimeout(searchTimer);
  searchTimer = setTimeout(() => {
    pushHistory();
    state.q = els.q.value.trim();
    state.offset = 0;
    state.pendingNextAdjust = false;
    loadCurrent();
  }, 320);
});
els.q.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.isComposing) {
    e.preventDefault();
    clearTimeout(searchTimer);
    pushHistory();
    state.q = els.q.value.trim();
    state.offset = 0;
    state.pendingNextAdjust = false;
    loadCurrent();
  }
});

async function doJump() {
  const raw = els.jump.value.trim();
  if (!raw) return;
  try {
    const data = await jsonFetch('/api/locate?q=' + encodeURIComponent(raw));
    if (data.index == null) { toast('找不到「' + raw + '」；可试条目号或 ZIID', true); return; }
    pushHistory();
    state.q = '';
    els.q.value = '';
    state.filter = 'all';
    state.pendingNextAdjust = false;
    els.filters.querySelectorAll('button').forEach((b) => b.classList.toggle('on', b.dataset.filter === 'all'));
    state.offset = data.index;
    await loadCurrent();
    window.scrollTo({ top: 0, behavior: 'smooth' });
  } catch (e) {
    toast('定位失败：' + String(e.message || e), true);
  }
}

$('jump-btn').addEventListener('click', doJump);
els.jump.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.isComposing) { e.preventDefault(); doJump(); }
});
$('first-todo').addEventListener('click', async () => {
  pushHistory();
  state.q = '';
  els.q.value = '';
  state.filter = 'todo';
  state.offset = 0;
  state.pendingNextAdjust = false;
  els.filters.querySelectorAll('button').forEach((b) => {
    b.classList.toggle('on', b.dataset.filter === 'todo');
  });
  await loadCurrent();
  window.scrollTo({ top: 0, behavior: 'smooth' });
  if (!state.item) toast('全部标完了 🎉');
  else toast('已跳到第一个未标：' + state.item.ziid);
});

els.prev.addEventListener('click', () => go(-1));
els.next.addEventListener('click', () => go(1));
els.pageInput.addEventListener('keydown', (e) => {
  if (e.key !== 'Enter') return;
  const n = parseInt(els.pageInput.value, 10);
  if (n >= 1 && n <= state.total) {
    pushHistory();
    state.offset = n - 1;
    loadCurrent();
    window.scrollTo({ top: 0, behavior: 'smooth' });
  } else {
    els.pageInput.value = String(state.offset + 1);
  }
});

els.exportBtn.addEventListener('click', () => { window.location.href = '/api/export.tsv'; });
els.gotoBtn.addEventListener('click', openGoto);
$('goto-close').addEventListener('click', () => { els.gotoModal.hidden = true; });
els.gotoModal.addEventListener('click', (e) => {
  if (e.target === els.gotoModal) els.gotoModal.hidden = true;
});

els.help.addEventListener('click', (e) => {
  e.stopPropagation();
  els.helpPop.hidden = !els.helpPop.hidden;
});
document.addEventListener('click', (e) => {
  if (!els.helpPop.hidden && !e.target.closest('#help-pop') && !e.target.closest('#help')) {
    els.helpPop.hidden = true;
  }
});

document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') {
    if (!els.gotoModal.hidden) { els.gotoModal.hidden = true; return; }
    if (!els.helpPop.hidden) { els.helpPop.hidden = true; return; }
  }
  if (e.target.matches('input, textarea')) return;
  if (e.key === 'ArrowLeft') { e.preventDefault(); go(-1); }
  if (e.key === 'ArrowRight') { e.preventDefault(); go(1); }
});

/* ---------------------------------------------------------------- boot */
async function boot() {
  try {
    const data = await jsonFetch('/api/bootstrap');
    state.stats = data.stats || {};
    state.models = state.stats.models || {};
    renderStats();
    renderModels();
    if (!data.pdf_available) banner('PDF 不可用：' + (data.pdf || '') + '。请用 --pdf 指定 汉字海.pdf。', true);
  } catch (e) {
    banner('服务未就绪：' + String(e.message || e), true);
  }
  await loadCurrent();
}

// ── 多条模式（一次看 N 条）────────────────────────────────────────────
// 进组即用模型 top1 自动保存；每行下方显示 goto 链（带雪碧图：Z 页位 → ZI → U/W 或 ZI → ZI）。
state.batch = 1;
state.batchItems = [];
state.batchSaved = new Set();

const BATCH_SIZES = [1, 5];

function batchBtnLabel() {
  return state.batch === 1 ? '一次 1 条' : `一次 ${state.batch} 条`;
}

function updateBatchBtn() {
  const b = $('batch-btn');
  if (b) {
    b.textContent = batchBtnLabel();
    b.classList.toggle('on', state.batch > 1);
  }
}

async function loadBatch() {
  const params = new URLSearchParams({
    offset: String(state.offset),
    limit: String(state.batch),
    q: state.q,
    filter: state.filter,
  });
  const data = await jsonFetch('/api/items?' + params.toString());
  state.total = data.total || 0;
  state.offset = data.offset || 0;
  state.stats = data.stats || state.stats;
  state.models = state.stats.models || state.models;
  renderStats();
  renderModels();
  renderBatch(data);
  autoSaveBatch(data.items || []);
}

function renderBatch(data) {
  const items = data.items || [];
  state.batchItems = items;
  state.batchSaved = new Set();
  const focus = els.focus;
  focus.innerHTML = '';
  if (!items.length) {
    els.empty.hidden = false;
    els.empty.textContent = '这一组没有待标条目。';
    return;
  }
  els.empty.hidden = true;

  const wrap = h('div', 'batch');
  items.forEach((item) => wrap.appendChild(batchCard(item)));
  focus.appendChild(wrap);

  const bar = h('div', 'batch-bar');
  const nextGroup = h('button', 'btn dark', '下一组 →');
  nextGroup.type = 'button';
  nextGroup.addEventListener('click', async () => {
    state.offset += state.batch;
    await loadCurrent();
  });
  bar.appendChild(nextGroup);
  const retry = h('button', 'btn ghost', '重算本组链');
  retry.type = 'button';
  retry.addEventListener('click', () => {
    state.batchItems.forEach((it) => loadChain(it));
  });
  bar.appendChild(retry);
  const from = state.offset + 1;
  const to = state.offset + items.length;
  bar.appendChild(h('span', 'batch-info', `第 ${from}–${to} 条 / 共 ${fmt(state.total)}（${data.filter || state.filter}）`));
  focus.appendChild(bar);

  if (els.pager) els.pager.hidden = false;
  if (els.pageText) els.pageText.textContent = `${from}–${to} / ${fmt(state.total)}`;
  if (els.pageInfo) els.pageInfo.textContent = '多条模式：每按一次右箭头走一组';
  if (els.pageInput) els.pageInput.value = String(from);
  if (els.result) els.result.textContent = `多条模式：第 ${from}–${to} 条，共 ${fmt(state.total)} 条`;
}

function batchCard(item) {
  const card = h('div', 'bcard');
  card.dataset.ziid = item.ziid;

  const head = h('div', 'bcard-head');
  const img = h('img', 'bcard-glyph');
  img.src = glyphUrl(item.ziid);
  img.alt = '';
  img.addEventListener('error', () => { img.style.visibility = 'hidden'; });
  head.appendChild(img);

  const meta = h('div', 'bcard-meta');
  meta.appendChild(h('div', 'bcard-id', item.ziid));
  meta.appendChild(h('div', 'bcard-sub', `第 ${item.entry} 条 · ${item.page} 页 · ${item.seq} 行 · ${item.radical || '-'}部 ${item.strokes || '-'}画`));
  const st = h('div', 'bcard-status', item.annotation ? '已标：' + item.annotation.ids : (item.ghzh ? '总表：' + item.ghzh.ids : '未标'));
  st.dataset.role = 'status';
  meta.appendChild(st);
  head.appendChild(meta);

  const input = h('input', 'bcard-input');
  input.type = 'text';
  input.spellcheck = false;
  input.placeholder = 'IDS，回车保存';
  input.dataset.ziid = item.ziid;
  input.value = (item.annotation && item.annotation.ids) || (item.ghzh && item.ghzh.ids) || (item.ours || [])[0] || '';
  if (!item.annotation) input.classList.add('auto');
  head.appendChild(input);

  const save = h('button', 'btn tiny dark', '保存');
  save.type = 'button';
  save.addEventListener('click', () => saveBatchRow(item, input, st));
  head.appendChild(save);
  card.appendChild(head);

  const cands = h('div', 'bcard-cands');
  (item.ours || []).slice(0, 3).forEach((c) => {
    const b = h('button', 'chip', c);
    b.type = 'button';
    b.title = '咱的模型候选';
    b.addEventListener('click', () => { input.value = c; input.classList.remove('auto'); input.focus(); });
    cands.appendChild(b);
  });
  (item.gs || []).slice(0, 2).forEach((c) => {
    if ((item.ours || []).includes(c)) return;
    const b = h('button', 'chip gs', c);
    b.type = 'button';
    b.title = 'GlyphStudio 候选';
    b.addEventListener('click', () => { input.value = c; input.classList.remove('auto'); input.focus(); });
    cands.appendChild(b);
  });
  if (cands.children.length) card.appendChild(cands);

  const chain = h('div', 'bchain');
  chain.dataset.role = 'chain';
  chain.appendChild(h('span', 'bchain-empty', '链：计算中…'));
  card.appendChild(chain);

  input.addEventListener('keydown', (e) => {
    if (e.key !== 'Enter' || e.isComposing) return;
    e.preventDefault();
    saveBatchRow(item, input, st);
  });
  return card;
}

function chainOf(item) {
  const card = document.querySelector(`.bcard[data-ziid="${item.ziid}"]`);
  return card ? card.querySelector('[data-role="chain"]') : null;
}

async function loadChain(item, tries = 6) {
  const box = chainOf(item);
  if (!box) return;
  try {
    const d = await jsonFetch('/api/link/' + encodeURIComponent(item.ziid));
    const link = d.link;
    if (!link) {
      if (d.pending && tries > 0) { setTimeout(() => loadChain(item, tries - 1), 700); return; }
      box.innerHTML = '';
      box.appendChild(h('span', 'bchain-empty', '链：无 goto'));
      return;
    }
    renderChain(box, link);
  } catch (e) {
    box.innerHTML = '';
    box.appendChild(h('span', 'bchain-empty', '链：取失败'));
  }
}

function spriteImg(z, cls) {
  const im = h('img', cls || 'chain-sprite');
  im.src = glyphFor(z);
  im.alt = z;
  im.title = z;
  im.addEventListener('error', () => { im.style.display = 'none'; });
  return im;
}

function renderChain(box, link) {
  box.innerHTML = '';
  const src = link.z_sources || [];
  if (src.length) {
    src.slice(0, 3).forEach((z, i) => {
      if (i) box.appendChild(h('span', 'chain-sep', '·'));
      const a = h('span', 'chain-node z');
      a.appendChild(spriteImg(z));
      a.appendChild(h('span', 'chain-code', z));
      box.appendChild(a);
    });
    box.appendChild(h('span', 'chain-arrow', '→'));
  }
  const self = h('span', 'chain-node self');
  self.appendChild(spriteImg(link.ziid));
  self.appendChild(h('span', 'chain-code', link.ziid));
  if (link.lv1) self.appendChild(h('span', 'chain-lv', link.lv1));
  box.appendChild(self);

  const tgt = link.target || {};
  if (tgt.ziid) {
    box.appendChild(h('span', 'chain-arrow', '→'));
    const a = h('a', 'chain-node tgt');
    a.href = '#';
    a.addEventListener('click', (e) => { e.preventDefault(); gotoZiid(tgt.ziid); });
    a.appendChild(spriteImg(tgt.ziid));
    a.appendChild(h('span', 'chain-code', tgt.ziid));
    if (tgt.z) a.appendChild(h('span', 'chain-ch', tgt.z));
    if (tgt.by) a.appendChild(h('span', 'chain-by', '(' + tgt.by + ')'));
    box.appendChild(a);
  } else {
    box.appendChild(h('span', 'chain-arrow', '→'));
    box.appendChild(h('span', 'chain-empty', '未匹配'));
  }
  if (tgt.kind) box.appendChild(h('span', 'chain-kind', tgt.kind + ' 组'));
  if (link.lv_error) box.appendChild(h('span', 'chain-err', link.lv_error));
}

async function autoSaveBatch(items) {
  for (const item of items) {
    if (item.annotation) { loadChain(item); continue; }
    const ids = (item.ghzh && item.ghzh.ids) || (item.ours || [])[0] || '';
    if (!ids) { loadChain(item); continue; }
    const card = document.querySelector(`.bcard[data-ziid="${item.ziid}"]`);
    const st = card && card.querySelector('[data-role="status"]');
    const input = card && card.querySelector('.bcard-input');
    if (st) st.textContent = '自动保存中…';
    try {
      const r = await fetch('/api/annotate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ ziid: item.ziid, ids }),
      });
      const d = await r.json();
      if (!d.ok) throw new Error(d.error || 'save failed');
      item.annotation = { ids };
      if (input) { input.value = ids; input.classList.remove('auto'); }
      if (st) { st.textContent = '✓ 自动保存 ' + ids; st.classList.add('auto'); }
    } catch (e) {
      if (st) st.textContent = '自动保存失败：' + String(e.message || e);
    }
    loadChain(item, 8);
  }
}

async function saveBatchRow(item, input, st) {
  const ids = input.value.trim();
  if (!ids) { st.textContent = '空着不保存'; return; }
  st.textContent = '保存中…';
  st.classList.remove('auto');
  try {
    const r = await fetch('/api/annotate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ ziid: item.ziid, ids }),
    });
    const d = await r.json();
    if (!d.ok) throw new Error(d.error || 'save failed');
    input.classList.remove('auto');
    st.textContent = '✓ 已保存 ' + ids;
    item.annotation = { ids };
    loadChain(item, 8);
    return true;
  } catch (e) {
    st.textContent = '保存失败：' + String(e.message || e);
    return false;
  }
}

// 覆盖 go()/loadCurrent()：多条模式下按“组”走
const _singleGo = go;
go = function (delta) {
  if (state.batch > 1) {
    const next = state.offset + delta * state.batch;
    if (next < 0) return;
    state.offset = Math.min(next, Math.max(0, state.total - 1));
    loadCurrent();
    return;
  }
  return _singleGo(delta);
};

const _singleLoad = loadCurrent;
loadCurrent = async function () {
  if (state.batch > 1) return loadBatch();
  return _singleLoad();
};

updateBatchBtn();
const _batchBtn = $('batch-btn');
if (_batchBtn) {
  _batchBtn.addEventListener('click', async () => {
    const i = BATCH_SIZES.indexOf(state.batch);
    state.batch = BATCH_SIZES[(i + 1) % BATCH_SIZES.length];
    updateBatchBtn();
    state.pendingNextAdjust = false;
    await loadCurrent();
  });
}

boot();
