import { escape } from './atlas-figure.js';
import { closureAtlas, compareClosures, comparisonInk } from './atlas-closures.js';
import { drawSpace } from './atlas-space.js';

const style = c => '--domain:' + c.color + ';--wash:' + c.tint;
const label = c => c.axis === 'role' ? c.title : c.name;
const article = c => c.axis === 'role' ? 'modalities' : c.axis === 'layer' ? 'layers' : 'modules';

function token(c, active, open) {
  const short = { video: '视频', text: c.title === '图文条件' ? '图文' : '文字', reference:'参考', audio:'音频' };
  const title = short[c.key] || c.title;
  return `<span class="af-token" style="${style(c)}" data-on="${active}" data-picked="${open}">
    <button type="button" data-toggle-field="${c.key}" aria-label="切换${c.title}轮廓" aria-pressed="${active}" title="显示或隐藏${c.title}的边界">
      <svg width="19" height="17" viewBox="0 0 21 17" aria-hidden="true"><rect x="1.5" y="1.5" width="18" height="14" rx="6" fill="${active ? c.tint : 'none'}" stroke="currentColor" stroke-width="1.8" stroke-dasharray="${c.dash || 'none'}"/>${active ? '<path d="m6 8 3 3 6-6" fill="none" stroke="currentColor" stroke-width="1.6"/>' : ''}</svg>
    </button>
    <button type="button" data-see-field="${c.key}" aria-expanded="${open}" title="${c.title}的几何和生命周期">
      <span class="af-long">${title}</span><span class="af-short">${short[c.key] || c.name}</span></button></span>`;
}

function layerPicker(tree, definitions, c) {
  const groups = new Map();
  for (const n of tree.leaves) if (n.unit) {
    const key = n.unit.stack;
    if (!groups.has(key)) groups.set(key,[]);
    groups.get(key).push(n);
  }
  const options = [...groups].map(([key,ops]) => `<optgroup label="${escape(tree.records.get(key).label)}">` +
    ops.map(n=>`<option value="unit-${n.id}" ${c.unit?.op === n.id ? 'selected':''}>${n.unit.index+1} · ${escape(n.label)}</option>`).join('') +
    '</optgroup>').join('');
  return `<select data-layer-scope aria-label="主干或编解码层"><option value="main">${definitions.owner.title}</option>${options}</select>`;
}

function modulePicker(tree, definitions, c, other) {
  const options = (items, selected) => items.map(item =>
    `<option value="${item.key}" ${item.key===selected?'selected':''}>${item.title}</option>`).join('');
  const fields = `<div class="af-module-pair">
    <select data-module-scope aria-label="选择模块范围">${options(definitions.modules,c.key)}</select>
    <select data-compare-scope aria-label="叠加第二个模块" style="${style(comparisonInk)}">
      <option value="">叠加第二个模块…</option>${options(definitions.modules.filter(m=>m.key!==c.key),other?.key)}
    </select></div>`;
  if (!other) return fields;
  const { joint, forward, reverse } = compareClosures(tree,c,other);
  const label = id => escape(tree.records.get(id).label);
  function links(pairs, from, to) {
    if (!pairs.length) return '';
    return `<h4>${from.title} → ${to.title}</h4>` + pairs.map(([a,b]) =>
      `<button type="button" data-from-op="${a}" data-to-op="${b}">${label(a)} → ${label(b)}</button>`).join('');
  }
  return fields+`<div data-comparison="${other.key}" class="af-boundary af-overlap">
    <button type="button" data-swap-fields style="${style(other)}">查看${other.title} ↔</button>
    <details open><summary>共同 ${joint.length} 个操作 · 跨边界读取 ${forward.length+reverse.length} 条</summary>
    ${joint.length?`<p>重合操作　${joint.map(label).join('、')}</p>`:''}
    ${links(forward,c,other)}${links(reverse,other,c)}
    ${!forward.length && !reverse.length?'<p>没有跨过这两组操作边界的直接读取。通过中间模块仍可能产生影响。</p>':''}
    </details></div>`;
}

function inspector(tree, definitions, c, operation, other) {
  const current = operation.members.filter(id => c.members.has(id));
  const where = current.length === operation.members.length && !current.some(id => c.partialRanges.includes(id)) ? '选中操作在范围内' :
    current.length ? '选中气泡部分属于此范围' : '选中操作在范围外';
  const links = (pairs, side) => pairs.map(([a,b]) => {
    const from = tree.records.get(a), to = tree.records.get(b);
    return `<button type="button" data-port="${side ? b : a}">${escape(from.label)} → ${escape(to.label)}</button>`;
  }).join('');
  const points = c.points.map((p,i) => `<button type="button" data-lifetime="${i}" title="逻辑序号 ${p.index+1} · ${escape(tree.records.get(p.id).label)}" aria-pressed="${p.id === operation.id && p.index === operation.first}"><small>${i+1}</small>${escape(p.label)}</button>`).join('');
  const options = c.axis === 'layer' ? layerPicker(tree,definitions,c) :
    c.axis === 'module' ? modulePicker(tree,definitions,c,other) : '';
  const total = c.members.size - c.partialRanges.length;
  return `<section class="af-domain" data-field="${c.key}" data-chapter="${article(c)}" style="${style(c)}">
    <div class="af-domain-head"><strong>${c.axis === 'role' ? '模态' : c.name} · ${escape(c.title)}</strong><button type="button" data-close-field aria-label="收起闭包说明">×</button></div>
    ${options}
    <p class="af-equation">${escape(c.formula)}</p>
    ${drawSpace(tree,c)}
    <p>${escape(c.geometry)}</p>
    <h3>生命周期</h3>
    <div class="af-life">${points}</div>
    <p>${escape(c.life)}</p>
    ${c.parameter ? `<code>${escape(c.parameter)}</code>` : ''}
    <details class="af-boundary">
      <summary>${where} · ${total} 个操作${c.partialRanges.length ? '，另含 ' + c.partialRanges.length + ' 个重复段' : ''}</summary>
      <p>轮廓包含直接操作和参与的折叠范围。圆点表示气泡只有部分成员属于此范围。切口列出跨边界的算子读取，单独的行由上方轨迹标明。</p>
      ${c.input.length ? `<h4>进入 · ${c.input.length}</h4>${links(c.input,false)}` : ''}
      ${c.output.length ? `<h4>离开 · ${c.output.length}</h4>${links(c.output,true)}` : ''}
    </details>
    <div class="af-options">
      <button type="button" data-read-proof="${article(c)}">全文跟读</button>
      <button type="button" data-essay="${article(c)}" aria-expanded="false">展开推导</button>
      ${c.experiment ? `<button type="button" data-domain-run="${c.experiment}">运行相关对照</button>` : ''}
      <button type="button" data-only="${c.key}">仅显示此范围</button>
    </div>
    <div class="af-essay" data-article hidden></div>
  </section>`;
}

export function createClosureView({ bar, box, surface, initial, compare, change, signal }) {
  let active = initial || '';
  let definitions, tree, operation, list, currentModule;
  const visible = new Set(['layer','module','video']);
  const id = c => c.axis === 'role' ? c.key : c.axis;
  function refresh() {
    const pinned = definitions.lookup(active);
    const currentLayer = pinned?.axis === 'layer' ? pinned : definitions.layerAt(operation);
    currentModule = pinned?.axis === 'module' ? pinned : definitions.defaultModule(operation);
    const available = [currentLayer, currentModule, ...definitions.roles];
    list = available.filter(c => visible.has(id(c)));
    const all = list.length === available.length;
    const second = definitions.items.get(compare);
    if (pinned?.axis !== 'module' || second?.axis !== 'module' || compare === active) compare = '';
    const other = compare && { ...second, ...comparisonInk };
    if (other) list.push(other);
    surface.fields(list, active);
    const signature = available.map(c => c.key + visible.has(id(c))).join('.') + '/' + active + '/' + tree.layer;
    if (bar.dataset.state !== signature) {
      bar.dataset.state = signature;
      bar.innerHTML = `<span class="af-field-title" title="点勾切换轮廓，点名称查看几何和生命周期">闭包</span>` +
        available.map(c => token(c,visible.has(id(c)),active === c.key)).join('') +
        `<button type="button" data-all-fields="${!all}" aria-label="${all ? '隐藏全部闭包' : '叠加全部闭包'}">${all ? '全隐' : '全显'}</button>`;
    }
    box.hidden = !pinned;
    if (!pinned) { box.replaceChildren(); return; }
    const prev = box.querySelector('[data-field="' + active + '"] [data-article][data-loaded]');
    box.innerHTML = inspector(tree, definitions, definitions.describe(pinned), operation, other);
    if (prev && !prev.hidden) {
      box.querySelector('[data-article]').replaceWith(prev);
      box.querySelector('[data-essay]').textContent = '收起推导';
      box.querySelector('[data-essay]').setAttribute('aria-expanded','true');
    }
  }
  function update(next, selected) {
    if (!tree) {
      visible.add(next.model === 'wan' ? 'text' : 'audio');
      if (initial === 'reference' || initial === 'text') visible.add(initial);
    }
    if (next !== tree) {
      definitions = closureAtlas(next);
      tree = next;
    }
    operation = selected;
    if (active === 'layer') active = 'main';
    if (active === 'module') active = definitions.defaultModule(operation).key;
    if (active === 'role') active = 'video';
    if (!definitions.lookup(active)) active = '';
    refresh();
  }
  function select(key) {
    active = key;
    const pinned = definitions.lookup(key);
    if (pinned) visible.add(id(pinned));
    refresh();
    change(active);
    box.parentElement.scrollTop = surface.level==='source'&&pinned?box.offsetTop-8:0;
  }
  bar.addEventListener('click', e => {
    const d = e.target.closest('button')?.dataset;
    if (!d) return;
    if (d.seeField) select(active === d.seeField ? '' : d.seeField);
    if (d.toggleField) {
      const name = id(definitions.items.get(d.toggleField));
      if (!visible.delete(name)) visible.add(name);
      if (d.toggleField === active && !visible.has(name)) select('');
      else refresh();
      bar.querySelector(`[data-toggle-field="${d.toggleField}"]`)?.focus({preventScroll:true});
    }
    if ('allFields' in d) {
      visible.clear();
      if (d.allFields === 'true') {
        for (const c of [definitions.owner, currentModule, ...definitions.roles]) visible.add(id(c));
        refresh();
      } else select('');
    }
  }, { signal });
  return {
    update, select,
    compareWith(key) {
      compare = key;
      select(active);
    },
    swap() {
      const other = compare;
      compare = active;
      select(other);
    },
    isolate() {
      visible.clear();
      visible.add(id(definitions.items.get(active)));
      compare = '';
      select(active);
    },
    get active() { return active; },
    get comparison() { return compare; },
    get selected() { return definitions.items.get(active); },
    get enabled() {
      return list.map(c => {
        const detailed = definitions.describe(definitions.items.get(c.key));
        return c.secondary ? { ...detailed, ...comparisonInk } : detailed;
      });
    },
    layerPoint(key) {
      const layer = definitions.lookup(key);
      select(key);
      return layer.points.find(p => layer.members.has(p.id));
    },
    modulePoint(key) {
      const c = definitions.items.get(key);
      if (key === compare) compare = active;
      select(key);
      return c.points.find(p => c.members.has(p.id)) || c.points[0];
    },
  };
}
