const SITE = 'http://106.12.154.220:12345';
const state = { filter: 'recommended', items: [], idx: 0, counts: null, busy: false };
const $ = (id) => document.getElementById(id);
const el = {
  filters: $('filters'), progress: $('progress'), card: $('card'),
  sGroup: $('s-group'), sId: $('s-id'), sConf: $('s-conf'), sImg: $('s-img'), sChar: $('s-char'), sIds: $('s-ids'), sMeta: $('s-meta'),
  tId: $('t-id'), tConf: $('t-conf'), tImg: $('t-img'), tChar: $('t-char'), tIds: $('t-ids'), tMeta: $('t-meta'),
  old: $('old'), target: $('target'), decision: $('decision'),
  prev: $('prev'), next: $('next'), approve: $('approve'), reject: $('reject'), skip: $('skip'),
  hint: $('hint'), flip: $('flip'),
};

function showImg(img, charEl, url, ch, label) {
  img.hidden = false;
  charEl.classList.remove('show');
  charEl.textContent = ch || '无字形';
  img.onerror = () => {
    img.hidden = true;
    charEl.classList.add('show');
    if (!ch) charEl.textContent = '无字形';
  };
  img.src = url;
}

function current() { return state.items[state.idx] || null; }

function render() {
  const it = current();
  if (!it) {
    el.card.innerHTML = `<div class="empty">没有候选。切到「全部」或「未审」看看。</div>`;
    el.progress.textContent = '0 / 0';
    [el.prev, el.next, el.approve, el.reject, el.skip].forEach((b) => { b.disabled = true; });
    return;
  }
  [el.prev, el.next, el.approve, el.reject, el.skip].forEach((b) => { b.disabled = false; });
  el.sGroup.textContent = it.group;
  el.sId.textContent = it.source;
  el.sConf.textContent = it.confidence === 'single' ? 'ZI 单字标注' : '仅 GHZH 辅助';
  el.sConf.className = 'conf ' + it.confidence;
  el.sIds.textContent = it.ids;
  el.sMeta.textContent = [
    it.source_char ? `字：${it.source_char}` : '',
    it.existing_redirect ? `现有 redirect：${it.existing_redirect}` : '无现有 redirect',
  ].filter(Boolean).join(' · ');
  showImg(el.sImg, el.sChar, `${SITE}/sprites/${encodeURIComponent(it.source)}.png?v=review`, it.source_char, it.source);

  el.tId.textContent = it.ziid;
  el.tConf.textContent = `第 ${it.entry} 条`;
  el.tConf.className = 'conf single';
  el.tIds.textContent = it.zi_ids || it.ids;
  el.tMeta.textContent = [
    it.zi_char ? `码位字：${it.zi_char}` : '无码位',
    it.zi_target ? `ZI 自身 goto → ${it.zi_target}` : 'ZI 无 goto，落 ZI 自身',
  ].filter(Boolean).join(' · ');
  showImg(el.tImg, el.tChar, `/glyph/${encodeURIComponent(it.ziid)}.png?v=20261126d`, it.zi_char, '');

  if (it.existing_redirect) {
    el.old.hidden = false;
    el.old.className = 'note warn';
    el.old.textContent = `⚠ ${it.source} 已有 redirect → ${it.existing_redirect}；通过会改道到 ${it.ziid}，需谨慎。`;
  } else {
    el.old.hidden = true;
  }
  if (it.zi_target) {
    el.target.hidden = false;
    el.target.className = 'note';
    el.target.textContent = `ZI 自身已经 goto ${it.zi_target}；通过后形成 ${it.source} → ${it.ziid} → ${it.zi_target}。`;
  } else {
    el.target.hidden = true;
  }
  el.decision.hidden = !it.decision;
  if (it.decision) {
    const map = { approve: ['ok', '已通过'], reject: ['bad', '已拒绝'], skip: ['', '已跳过'] };
    const [cls, label] = map[it.decision] || ['', it.decision];
    el.decision.className = 'note ' + cls;
    el.decision.textContent = `${it.source} → ${it.ziid}：${label}`;
  }

  const c = state.counts || {};
  el.progress.textContent = `${state.idx + 1} / ${state.items.length} · 通过 ${c.approved || 0} · 拒绝 ${c.rejected || 0}`;
  el.hint.textContent = `筛选：${filterLabel(state.filter)} · A 通过 · R 拒绝 · S 跳过 · ←/→ 切换`;
}

function filterLabel(f) {
  return ({ recommended: '推荐', single: '单字标注', pending: '未审', approved: '已通过', rejected: '已拒绝', all: '全部' })[f] || f;
}

async function load(filter) {
  state.filter = filter || state.filter;
  el.filters.querySelectorAll('button').forEach((b) => b.classList.toggle('on', b.dataset.filter === state.filter));
  const r = await fetch(`/api/tnp?filter=${encodeURIComponent(state.filter)}`);
  const data = await r.json();
  state.items = data.items || [];
  state.counts = data.counts || {};
  state.idx = 0;
  // 如果全部已审，尽量跳到第一个没审的
  if (state.filter === 'all' || state.filter === 'recommended') {
    const k = state.items.findIndex((x) => !x.decision);
    if (k >= 0) state.idx = k;
  }
  render();
}

async function decide(decision) {
  const it = current();
  if (!it || state.busy) return;
  state.busy = true;
  try {
    const r = await fetch('/api/tnp/decision', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ source: it.source, ziid: it.ziid, decision }),
    });
    if (!r.ok) throw new Error('save failed');
    it.decision = decision;
    if (state.counts) {
      if (decision === 'approve') state.counts.approved = (state.counts.approved || 0) + 1;
      if (decision === 'reject') state.counts.rejected = (state.counts.rejected || 0) + 1;
    }
    // 找下一条未审，找不到就停在原地下一条
    let next = -1;
    for (let k = state.idx + 1; k < state.items.length; k++) {
      if (!state.items[k].decision) { next = k; break; }
    }
    if (next < 0) {
      for (let k = 0; k < state.idx; k++) {
        if (!state.items[k].decision) { next = k; break; }
      }
    }
    if (next >= 0) state.idx = next;
    render();
  } catch (e) {
    el.hint.textContent = '保存失败：' + String(e.message || e);
  } finally {
    state.busy = false;
  }
}

function move(delta) {
  if (!state.items.length) return;
  state.idx = Math.max(0, Math.min(state.items.length - 1, state.idx + delta));
  render();
}

el.filters.addEventListener('click', (e) => {
  const b = e.target.closest('button[data-filter]');
  if (b) load(b.dataset.filter);
});
el.approve.addEventListener('click', () => decide('approve'));
el.reject.addEventListener('click', () => decide('reject'));
el.skip.addEventListener('click', () => decide('skip'));
el.prev.addEventListener('click', () => move(-1));
el.next.addEventListener('click', () => move(1));
el.flip.addEventListener('click', () => {
  const a = el.card.querySelector('.source');
  const b = el.card.querySelector('.target');
  if (a && b) el.card.insertBefore(b, a);
});
document.addEventListener('keydown', (e) => {
  if (e.target.matches('input, textarea')) return;
  const k = e.key.toLowerCase();
  if (k === 'a') { e.preventDefault(); decide('approve'); }
  else if (k === 'r') { e.preventDefault(); decide('reject'); }
  else if (k === 's') { e.preventDefault(); decide('skip'); }
  else if (e.key === 'ArrowLeft') { e.preventDefault(); move(-1); }
  else if (e.key === 'ArrowRight') { e.preventDefault(); move(1); }
});

load('recommended');
