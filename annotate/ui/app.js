const state = {
  items: [],
  byId: new Map(),
  filter: 'all',
  group: '',
  page: 1,
  pageSize: 120,
  meta: {},
  project: {},
};

const els = {
  list: document.getElementById('list'),
  empty: document.getElementById('empty'),
  bar: document.getElementById('bar'),
  progressText: document.getElementById('progress-text'),
  progressPct: document.getElementById('progress-pct'),
  filters: document.getElementById('filters'),
  counts: {
    all: document.getElementById('c-all'),
    todo: document.getElementById('c-todo'),
    done: document.getElementById('c-done'),
    agree: document.getElementById('c-agree'),
    lv1: document.getElementById('c-lv1'),
  },
  models: document.getElementById('models'),
  groupFilters: document.getElementById('group-filters'),
  pager: document.getElementById('pager'),
  autoJump: document.getElementById('auto-jump'),
  exportBtn: document.getElementById('export'),
  toast: document.getElementById('toast'),
};

const SOURCE_LABEL = { both: '两模型一致', ours: '咱的模型', gs: 'GlyphStudio', manual: '手动填写' };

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
  clearTimeout(toast._t);
  toast._t = setTimeout(() => { els.toast.hidden = true; }, 2600);
}

function counts() {
  const total = state.items.length;
  const done = state.items.filter((it) => it.annotation).length;
  const agree = state.items.filter((it) => it.agree).length;
  const lv1 = state.items.filter((it) => it.agree_kind === 'lv1').length;
  els.counts.all.textContent = total;
  els.counts.todo.textContent = total - done;
  els.counts.done.textContent = done;
  els.counts.agree.textContent = agree;
  if (els.counts.lv1) els.counts.lv1.textContent = lv1;
  const pct = total ? Math.round((done / total) * 100) : 0;
  els.bar.style.width = pct + '%';
  els.progressText.textContent = `已标注 ${done} / ${total}`;
  els.progressPct.textContent = pct + '%';
}

function renderProject() {
  const p = state.project || {};
  const label = p.label || '缺结构';
  document.title = `${label} · IDS 标注`;
  const mark = document.getElementById('brand-mark');
  const sub = document.getElementById('brand-sub');
  if (mark) mark.textContent = p.mark || 'IDS';
  if (sub) sub.textContent = `${label} · 缺结构`;
}

function renderModels() {
  const m = state.meta || {};
  els.models.textContent = '';
  const parts = [];
  const ours = m.ours || {};
  const gs = m.gs || {};
  if (ours.checkpoint) {
    parts.push(`<span><i class="dot ours"></i><b>咱的模型</b> ${escapeHtml(ours.checkpoint.split('/').pop() || '')} · beam ${ours.beam ?? '?'}</span>`);
  }
  if (gs.ids_dir) {
    parts.push(`<span><i class="dot gs"></i><b>GlyphStudio</b> ${gs.ensemble ? 'ensemble' : 'single'} · beam ${gs.beam ?? '?'}</span>`);
  }
  if (m.generated_at) parts.push(`<span>预测 ${escapeHtml(m.generated_at.replace('T', ' ').slice(0, 16))}</span>`);
  els.models.innerHTML = parts.join('');
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

function badges(card, item) {
  const box = card.querySelector('.badges');
  box.textContent = '';
  if (item.annotation) box.appendChild(h('span', 'badge done', '已标注'));
  if (item.agree) {
    const label = item.agree_kind === 'lv1' ? '两模型 lv1 一致' : '两模型一致';
    const badge = h('span', 'badge agree', label);
    badge.title = item.agree_kind === 'lv1'
      ? '两条 top-1 写法不同，折成 lv1 后是同一个字/结构'
      : '两条 top-1 逐字相同';
    box.appendChild(badge);
  } else if (item.agree_kind === 'single') {
    const badge = h('span', 'badge', '单模型');
    badge.title = '这批只跑了咱的模型，top-1 直接作提案';
    box.appendChild(badge);
  }
  if (!item.annotation && !item.agree && item.agree_kind !== 'single') {
    box.appendChild(h('span', 'badge', '待标注'));
  }
}

function idsNode(text) {
  const wrap = h('span', 'ids');
  for (const ch of text) {
    const cp = ch.codePointAt(0);
    if (cp >= 0x2ff0 && cp <= 0x2fff) wrap.appendChild(h('span', 'op', ch));
    else if (ch === '？' || ch === '?' || ch === '⬚') wrap.appendChild(h('span', 'wild', ch));
    else wrap.appendChild(document.createTextNode(ch));
  }
  return wrap;
}

function candidateList(card, item, kind) {
  const list = card.querySelector(`.model.${kind} .cands`);
  const cands = item[kind] || [];
  if (!cands.length) {
    list.appendChild(h('div', 'none', kind === 'gs' ? '这批没用 GlyphStudio（只有咱的模型）' : '无预测'));
    return;
  }
  cands.forEach((cand, i) => {
    const ids = typeof cand === 'string' ? cand : cand.ids;
    const btn = h('button', 'cand' + (i === 0 ? ' top' : ''));
    btn.type = 'button';
    btn.dataset.ids = ids;
    btn.dataset.kind = kind;
    btn.dataset.rank = String(i + 1);
    btn.appendChild(h('span', 'rank', String(i + 1)));
    btn.appendChild(idsNode(ids));
    // lv1/lv2 折算（ids.zi.tools）：两个模型常常只是详略不同，折完是同一个字/结构
    if (cand.lv1) btn.appendChild(h('span', 'lv', `lv1 ${cand.lv1}`));
    if (cand.lv2) btn.appendChild(h('span', 'lv', `lv2 ${cand.lv2}`));
    btn.addEventListener('click', () => choose(card, item, btn, kind, i + 1, ids));
    list.appendChild(btn);
  });
}

function choose(card, item, btn, kind, rank, ids) {
  const input = card.querySelector('.ids-input');
  input.value = ids;
  input.classList.remove('prefilled');
  card.querySelectorAll('.cands button.selected').forEach((b) => b.classList.remove('selected'));
  btn.classList.add('selected');
  const label = kind === 'ours' ? '咱的模型' : 'GlyphStudio';
  setStatus(card, `已选 ${label} 第 ${rank} 名`, '');
  input.focus();
}

function setStatus(card, text, cls) {
  const el = card.querySelector('.status');
  el.textContent = text || '';
  el.className = 'status' + (cls ? ' ' + cls : '');
}

function renderGroupFilters() {
  if (!els.groupFilters) return;
  const counts = new Map();
  for (const it of state.items) {
    const g = it.group || '?';
    counts.set(g, (counts.get(g) || 0) + 1);
  }
  if (counts.size < 2) { els.groupFilters.hidden = true; return; }
  els.groupFilters.hidden = false;
  els.groupFilters.textContent = '';
  const mk = (val, label, n) => {
    const b = h('button', val === state.group ? 'on' : '');
    b.type = 'button';
    b.dataset.group = val;
    b.textContent = label;
    b.appendChild(h('b', '', String(n)));
    return b;
  };
  els.groupFilters.appendChild(mk('', '全部组', state.items.length));
  for (const [g, n] of [...counts.entries()].sort((a, b) => b[1] - a[1])) {
    els.groupFilters.appendChild(mk(g, g + ' 组', n));
  }
}

function applyDefault(card, item) {
  const input = card.querySelector('.ids-input');
  const proposal = card.querySelector('.proposal');
  if (item.annotation) {
    input.value = item.annotation.ids;
    input.classList.remove('prefilled');
    proposal.hidden = true;
    setStatus(card, `已保存（${SOURCE_LABEL[item.annotation.source] || item.annotation.source}）`, 'ok');
    return;
  }
  if (item.proposal) {
    input.value = item.proposal;
    input.classList.add('prefilled');
    proposal.hidden = false;
    if (item.agree_kind === 'lv1') {
      const lv = item.agree_lv1 || '';
      proposal.textContent = `两模型只是详略不同，lv1 上一致${lv ? '（' + lv + '）' : ''}，已按提案预填`;
      setStatus(card, `两模型 lv1 一致${lv ? '（' + lv + '）' : ''}，可直接保存或改成分解更细的写法`, 'ok');
    } else if (item.agree_kind === 'single') {
      proposal.textContent = '这批只有咱的模型，已按 top-1 预填';
      setStatus(card, '单模型提案（咱的模型 top-1），可直接保存或修改', 'ok');
    } else {
      proposal.textContent = '两模型 top-1 一致，已按提案预填';
      setStatus(card, '两模型 top-1 一致，已按提案预填；可直接保存或修改', 'ok');
    }
  } else {
    input.value = '';
    input.classList.remove('prefilled');
    proposal.hidden = true;
    setStatus(card, '两模型不一致，请点候选或自己填', '');
  }
}

function makeCard(item) {
  const card = h('article', 'card' + (item.annotation ? ' done' : '') + (item.agree ? ' agree' : ''));
  card.dataset.ziid = item.ziid;

  const glyph = h('div', 'glyph');
  const img = h('img');
  img.src = '/' + item.glyph;
  img.alt = item.ziid;
  img.loading = 'lazy';
  glyph.appendChild(img);
  const ziidRow = h('div', 'ziid', item.ziid);
  if (item.group) ziidRow.appendChild(h('span', 'group', item.group));
  glyph.appendChild(ziidRow);
  const cpParts = [item.cp, item.radical ? `部首 ${item.radical}` : '', item.strokes ? `${item.strokes} 画` : '']
    .filter(Boolean);
  glyph.appendChild(h('div', 'cp', cpParts.join(' · ')));
  const badgeBox = h('div', 'badges');
  glyph.appendChild(badgeBox);
  card.appendChild(glyph);

  if (item.current) {
    const cur = h('div', 'current');
    cur.appendChild(h('span', 'cur-label', '现有 ids'));
    cur.appendChild(idsNode(item.current));
    const fill = h('button', 'btn tiny', '填入');
    fill.type = 'button';
    fill.title = '把现有 ids 放进输入框，改掉其中的 ⬚ / ？';
    fill.addEventListener('click', () => {
      const input = card.querySelector('.ids-input');
      input.value = item.current;
      input.classList.remove('prefilled');
      input.focus();
      setStatus(card, '已把现有 ids 填进输入框，把 ⬚ / ？ 换成实际部件', '');
    });
    cur.appendChild(fill);
    card.appendChild(cur);
  }

  const hasGs = (item.gs || []).length > 0;
  if (!hasGs) card.classList.add('single');
  for (const kind of ['ours', 'gs']) {
    if (kind === 'gs' && !hasGs) continue;
    const model = h('section', 'model ' + kind);
    const title = h('h3');
    title.appendChild(h('i', 'dot'));
    title.appendChild(document.createTextNode(kind === 'ours' ? '咱的模型' : 'GlyphStudio'));
    title.appendChild(h('em', '', kind === 'ours'
      ? (state.meta.ours?.checkpoint || '').split('/').pop().replace('.pt', '')
      : (state.meta.gs?.ensemble ? 'IDS ensemble' : 'IDS single')));
    model.appendChild(title);
    const box = h('div', 'cands');
    model.appendChild(box);
    card.appendChild(model);
  }

  const editor = h('div', 'editor');
  const proposal = h('div', 'proposal', '两模型 top-1 一致，已按提案预填');
  proposal.hidden = true;
  editor.appendChild(proposal);
  const row = h('div', 'editor-row');
  const input = h('input', 'ids-input');
  input.type = 'text';
  input.placeholder = '填 IDS，例如 ⿰𧾷靣（回车保存）';
  input.spellcheck = false;
  row.appendChild(input);

  const actions = h('div', 'actions');
  const save = h('button', 'btn primary', '保存');
  save.type = 'button';
  const clear = h('button', 'btn ghost', '清除');
  clear.type = 'button';
  const next = h('button', 'btn ghost', '下一条 ↓');
  next.type = 'button';
  actions.append(save, clear, next);
  row.appendChild(actions);
  editor.appendChild(row);
  editor.appendChild(h('div', 'status'));
  card.appendChild(editor);

  badges(card, item);
  candidateList(card, item, 'ours');
  if (hasGs) candidateList(card, item, 'gs');
  applyDefault(card, item);

  input.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.isComposing) {
      e.preventDefault();
      saveCard(card, item);
    }
  });
  save.addEventListener('click', () => saveCard(card, item));
  clear.addEventListener('click', () => clearCard(card, item));
  next.addEventListener('click', () => scrollNext(card, true));

  return card;
}

function advanceAfterSave(card) {
  const rest = visibleCards().find((c) => c !== card && !state.byId.get(c.dataset.ziid)?.annotation);
  if (rest) {
    rest.scrollIntoView({ behavior: 'smooth', block: 'center' });
    rest.querySelector('.ids-input').focus({ preventScroll: true });
    return;
  }
  // 本页没有待标注的了：翻到后面第一页还有未标注的
  const scope = scopeItems();
  const start = state.page * state.pageSize;
  const idx = scope.findIndex((it, i) => i >= start && !it.annotation);
  if (idx < 0) {
    toast('这一批都标完了 🎉');
    return;
  }
  state.page = Math.floor(idx / state.pageSize) + 1;
  renderPage();
  window.scrollTo({ top: 0 });
  const target = visibleCards().find((c) => !state.byId.get(c.dataset.ziid)?.annotation);
  if (target) target.querySelector('.ids-input').focus({ preventScroll: true });
}

async function saveCard(card, item) {
  const input = card.querySelector('.ids-input');
  const ids = input.value.trim();
  if (!ids) {
    toast('先点一个候选或填一个 IDS', true);
    input.focus();
    return;
  }
  const btn = card.querySelector('.btn.primary');
  btn.disabled = true;
  btn.textContent = '保存中…';
  try {
    const r = await fetch('/api/annotate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ ziid: item.ziid, ids }),
    });
    const data = await r.json();
    if (!r.ok || !data.ok) throw new Error(data.error || '保存失败');
    item.annotation = data.row;
    card.classList.add('done');
    badges(card, item);
    const t = (data.row.saved_at || '').slice(11, 16);
    if (data.warning) {
      setStatus(card, `已保存 ${t}，但${data.warning}`, 'warn');
    } else {
      setStatus(card, `已保存 ${t}（${SOURCE_LABEL[data.row.source] || data.row.source}）`, 'ok');
    }
    syncStats(data.stats);
    if (els.autoJump.checked) setTimeout(() => advanceAfterSave(card), 120);
  } catch (e) {
    toast(String(e.message || e), true);
  } finally {
    btn.disabled = false;
    btn.textContent = '保存';
  }
}

async function clearCard(card, item) {
  const input = card.querySelector('.ids-input');
  if (!item.annotation) {
    input.value = '';
    input.classList.remove('prefilled');
    card.querySelector('.proposal').hidden = true;
    card.querySelectorAll('.cands button.selected').forEach((b) => b.classList.remove('selected'));
    setStatus(card, '已清空输入；可点候选或自己填', '');
    return;
  }
  try {
    const r = await fetch('/api/annotate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ ziid: item.ziid, ids: '' }),
    });
    const data = await r.json();
    if (!r.ok || !data.ok) throw new Error(data.error || '清除失败');
    item.annotation = null;
    card.classList.remove('done');
    badges(card, item);
    card.querySelectorAll('.cands button.selected').forEach((b) => b.classList.remove('selected'));
    applyDefault(card, item);
    syncStats(data.stats);
    toast('已清除这一条的标注');
  } catch (e) {
    toast(String(e.message || e), true);
  }
}

function syncStats(s) {
  if (!s) { counts(); return; }
  const total = s.total, done = s.annotated, agree = s.agree;
  els.counts.all.textContent = total;
  els.counts.todo.textContent = total - done;
  els.counts.done.textContent = done;
  els.counts.agree.textContent = agree;
  if (els.counts.lv1 && s.agree_lv1 != null) els.counts.lv1.textContent = s.agree_lv1;
  const pct = total ? Math.round((done / total) * 100) : 0;
  els.bar.style.width = pct + '%';
  els.progressText.textContent = `已标注 ${done} / ${total}`;
  els.progressPct.textContent = pct + '%';
}

function visibleCards() {
  return [...els.list.children].filter((c) => !c.hidden);
}

function scrollNext(card, manual) {
  const cards = visibleCards();
  const i = cards.indexOf(card);
  const after = i >= 0 ? cards.slice(i + 1).concat(cards.slice(0, i + 1)) : cards;
  const target = after.find((c) => !state.byId.get(c.dataset.ziid)?.annotation);
  if (!target) {
    toast('这一页都标注完了，可以翻下一页');
    return;
  }
  target.scrollIntoView({ behavior: 'smooth', block: 'center' });
  target.querySelector('.ids-input').focus({ preventScroll: true });
  if (manual && target === card) toast('当前这条还没保存');
}

/* ---------- 筛选 + 分页 ---------- */

function scopeItems() {
  return state.items.filter((it) => {
    if (state.group && it.group !== state.group) return false;
    if (state.filter === 'todo') return !it.annotation;
    if (state.filter === 'done') return !!it.annotation;
    if (state.filter === 'agree') return it.agree;
    if (state.filter === 'lv1') return it.agree_kind === 'lv1';
    return true;
  });
}

function emptyText() {
  return state.filter === 'done' ? '还没有标注过的字。'
    : state.filter === 'agree' ? '没有两模型一致的条目。'
    : state.filter === 'lv1' ? '没有「写法不同但 lv1 相同」的条目。'
    : '这个筛选下没有字。';
}

function renderPager(scopeLen, pages) {
  if (!els.pager) return;
  if (pages <= 1) { els.pager.hidden = true; els.pager.textContent = ''; return; }
  els.pager.hidden = false;
  els.pager.textContent = '';
  const first = (state.page - 1) * state.pageSize + 1;
  const last = Math.min(scopeLen, state.page * state.pageSize);

  const prev = h('button', '', '← 上一页');
  prev.type = 'button';
  prev.disabled = state.page <= 1;
  prev.addEventListener('click', () => { state.page -= 1; renderPage(); window.scrollTo({ top: 0 }); });

  const next = h('button', '', '下一页 →');
  next.type = 'button';
  next.disabled = state.page >= pages;
  next.addEventListener('click', () => { state.page += 1; renderPage(); window.scrollTo({ top: 0 }); });

  const jump = h('input');
  jump.type = 'number';
  jump.min = '1';
  jump.max = String(pages);
  jump.value = String(state.page);
  jump.title = '跳到第几页，回车';
  jump.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.isComposing) {
      const n = parseInt(jump.value, 10);
      if (n >= 1 && n <= pages) { state.page = n; renderPage(); window.scrollTo({ top: 0 }); }
      else jump.value = String(state.page);
    }
  });

  els.pager.append(prev, next,
    h('span', '', `第 ${state.page} / ${pages} 页`), jump);
  els.pager.appendChild(h('span', 'pg-info', `本页 ${first}–${last}，共 ${scopeLen} 条`));
}

function renderPage() {
  const scope = scopeItems();
  const pages = Math.max(1, Math.ceil(scope.length / state.pageSize));
  state.page = Math.min(Math.max(1, state.page), pages);
  const slice = scope.slice((state.page - 1) * state.pageSize, state.page * state.pageSize);
  els.list.textContent = '';
  for (const it of slice) els.list.appendChild(makeCard(it));
  els.empty.hidden = scope.length !== 0;
  els.empty.textContent = emptyText();
  renderPager(scope.length, pages);
}

function firstTodoPage() {
  const todo = state.items.filter((it) => {
    if (state.group && it.group !== state.group) return false;
    return !it.annotation;
  });
  if (!todo.length) return 0;
  const target = todo[0];
  const scope = scopeItems();
  const idx = scope.indexOf(target);
  return idx < 0 ? 0 : Math.floor(idx / state.pageSize) + 1;
}

async function init() {
  try {
    const r = await fetch('/api/items');
    const data = await r.json();
    if (!data.ok) throw new Error(data.error || '加载失败');
    state.items = data.items || [];
    state.items.forEach((it) => state.byId.set(it.ziid, it));
    state.meta = data.models || {};
    state.project = data.project || {};
    renderProject();
    renderModels();
    const ruleEl = document.querySelector('.topbar .rule');
    if (ruleEl && !state.items.some((it) => (it.gs || []).length)) {
      ruleEl.textContent = '这批只跑了咱的模型 · top-1 直接作提案';
      document.querySelectorAll('.filters button[data-filter="agree"], .filters button[data-filter="lv1"]')
        .forEach((b) => { b.hidden = true; });
    }
    renderGroupFilters();
    syncStats({ total: data.total, annotated: data.annotated, agree: data.agree, agree_lv1: data.agree_lv1 });
    if (!data.generated_at) {
      els.models.textContent = '还没有 predictions.json —— 先运行 annotate/predict.py';
    }
    state.page = firstTodoPage() || 1;
    renderPage();
  } catch (e) {
    els.list.textContent = '';
    els.empty.hidden = false;
    els.empty.textContent = '加载失败：' + String(e.message || e);
  }
}

els.filters.addEventListener('click', (e) => {
  const btn = e.target.closest('button[data-filter]');
  if (!btn) return;
  state.filter = btn.dataset.filter;
  state.page = 1;
  els.filters.querySelectorAll('button').forEach((b) => b.classList.toggle('on', b === btn));
  renderPage();
  window.scrollTo({ top: 0, behavior: 'smooth' });
});

els.exportBtn.addEventListener('click', () => {
  window.location.href = '/api/export.tsv';
});

els.groupFilters.addEventListener('click', (e) => {
  const btn = e.target.closest('button[data-group]');
  if (!btn) return;
  state.group = btn.dataset.group;
  state.page = 1;
  els.groupFilters.querySelectorAll('button').forEach((b) => b.classList.toggle('on', b === btn));
  renderPage();
});

init();
