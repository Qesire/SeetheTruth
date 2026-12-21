import { escape } from './atlas-figure.js';
import { mathById, essayById } from './atlas-math.js';
import { mathAt } from './atlas-projection.js';
import { atlasResource } from './atlas-resources.js';

const articlePath = (base, item) => base + 'questions/' + item.slug + '/';
const palette = item => '--ink-math:' + item.color + ';--tint-math:' + item.tint;

export function renderStructure(tree, projection, operation, abstract, base) {
  const node = mathAt(projection, operation);
  const chapter = mathById.get(node.family);
  const nextModel = tree.model === 'wan' ? 'H3' : 'Wan';
  const chronological = (a, b) => a.first - b.first || a.last - b.last;
  const members = node.members.map(id => tree.records.get(id)).sort(chronological);
  const occurrences = [...projection.nodes.values()].filter(n => n.family === node.family).sort(chronological);
  const list = occurrences.map(n => `<button type="button" data-occurrence="${n.id}"
    aria-pressed="${n.id === node.id}" title="${escape(n.section)}">${escape(n.label)}</button>`).join('');
  const links = node.secondary.map(id => {
    const item = mathById.get(id);
    return `<button type="button" data-related="${id}" style="${palette(item)}">${item.name}</button>`;
  }).join('');
  const choices = members.map(n => `<option value="${n.id}" ${n.id === operation.id ? 'selected' : ''}>${n.first + 1} · ${escape(n.label)}</option>`).join('');
  const offline = location.protocol === 'file:';
  const header = `<span class="af-symbol"><svg width="21" height="21" viewBox="0 0 24 24" aria-hidden="true"><path d="${chapter.icon}" stroke="currentColor" fill="none" stroke-width="1.8" stroke-linejoin="round" stroke-linecap="round"/></svg>
    ${chapter.number}　${chapter.name}</span><span class="af-formula">${escape(chapter.formula)}</span>`;
  return `<div class="af-math-card" style="${palette(chapter)}" data-chapter="${chapter.id}">
    <div class="af-math-name">${header}</div>
    <h3>${chapter.prompt}</h3>
    <p>${chapter.rule}</p>
    <div class="af-options"><button type="button" data-read-proof="${chapter.id}">全文跟读</button>
      <button type="button" data-essay="${chapter.id}" aria-expanded="false">展开推导</button>
      <button type="button" data-follow="${chapter.id}">图上跟读</button>
      <button type="button" data-counterpart="${chapter.id}" title="两侧分别记住本结构的上次位置，首次从预测 1、第 1 层进入">对照 ${nextModel} ↗</button>
      ${offline ? '' : `<a href="${escape(articlePath(base, chapter))}" rel="noopener" target="_blank">全文 ↗</a>`}
    </div>
    <div class="af-essay" data-article hidden></div>
    ${occurrences.length > 1 ? `<p class="af-caption">同一结构在图中的 ${occurrences.length} 处落点</p><div class="af-series">${list}</div>` : ''}
    ${abstract ? `<p class="af-caption">${escape(node.label)} · ${members.length} 个操作或折叠范围</p>
      <div class="af-options"><select data-member aria-label="此处所含操作">${choices}</select>
      <button type="button" data-drill>看操作</button></div>` : ''}
    ${links ? `<div class="af-related">还涉及 ${links}</div>` : ''}
  </div>`;
}

// Online and offline readers use exactly the same Astro-rendered article,
// including its typeset equations. Only the article body is brought in.
export function createReader(base, signal) {
  const cache = new Map();
  async function content(id, url, attempt) {
    const response = await fetch(url, { signal: attempt, mode: 'same-origin', redirect: 'error' });
    if (!response.ok) throw Error('文章加载失败');
    const doc = new DOMParser().parseFromString(await response.text(), 'text/html');
    const body = doc.querySelector('[data-math-article="' + id + '"]');
    if (!body) throw Error('缺少文章');
    body.querySelectorAll('script,iframe,form,object,embed').forEach(n => n.remove());
    return body;
  }
  return async button => {
    const id = button.dataset.essay;
    const area = button.closest('[data-chapter]').querySelector('[data-article]');
    const open = area.hidden;
    area.hidden = !open;
    button.setAttribute('aria-expanded', String(open));
    button.textContent = open ? '收起推导' : '展开推导';
    if (!open || area.dataset.loaded) return;
    area.textContent = '正在读取推导…';
    try {
      const template = document.querySelector('template[data-math-essay="' + id + '"]');
      if (!template && !cache.has(id)) {
        const url = new URL(articlePath(base, essayById.get(id)), location.href);
        cache.set(id, atlasResource(url, signal, (href, attempt) => content(id, href, attempt)));
      }
      const body = template?.content || await cache.get(id).get(message => {
        if (area.isConnected && message) area.textContent = message;
      });
      if (signal.aborted || !area.isConnected) return;
      area.replaceChildren(body.cloneNode(true));
      area.dataset.loaded = id;
      for (const link of area.querySelectorAll('a')) {
        link.target = '_blank';
        link.rel = 'noopener noreferrer';
      }
    } catch {
      if (signal.aborted || !area.isConnected) return;
      area.innerHTML = '<button type="button" data-retry-essay>推导加载中断，点此重试</button>';
      area.firstElementChild.onclick = () => { area.hidden = true; button.click(); };
    }
  };
}
