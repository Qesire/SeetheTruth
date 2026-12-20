import { executionTree, projectExecution, paths } from './atlas-execution.js';
import { drawFigure, escape, format, reading } from './atlas-figure.js';
import { interventions, runExperiment } from './atlas-experiment.js';

const targets = { encode: 'encode', entry: 'entry', attention: 'attention', write: 'write', loop: 'head', decode: 'decode' };
const initial = { encode: 'vae', entry: 'patch', attention: 'q', cross: 'crossq', write: 'up', head: 'vhead', decode: 'decode0' };
const button = (key, id, label) => `<button type="button" data-${key}="${id}">${escape(label)}</button>`;
const options = count => Array.from({ length: count }, (_, i) => `<option value="${i}">${i + 1} / ${count}</option>`).join('');
const external = (url, title) => url && /^(https?:\/\/|\/(?!\/)|\.\.?\/)/.test(url) ?
  `<a href="${escape(url)}" target="_blank" rel="noreferrer">${escape(title)} ↗</a>` : '';

function renderReadout(tree, n, result) {
  const probe = reading(tree, result, n);
  const heading = `<p class="af-scope">${escape(result.scope)} · 已复跑</p>`;
  if (result.demo) {
    const { dense, current, rows } = result.demo;
    const bars = rows.map(row => `<div class="af-pair"><span>${row.id}</span><div>
        <i style="width:${100 * row.denseProb}%"></i><i style="width:${100 * row.currentProb}%"></i>
      </div><span>${(100 * row.denseProb).toFixed(1)} → ${(100 * row.currentProb).toFixed(1)}%</span></div>`).join('');
    return heading + `<h4>音频份额 ${format(dense.audioShare)} → ${format(current.audioShare)}</h4>
      <p>两条音频边的质量合计仍为 4。删除 V:1 后，共同分母从 ${format(dense.denominator)} 降到 ${format(current.denominator)}。</p>
      <p>每个键的概率，上行为基线，下行为干预。</p>
      <div class="af-plot" aria-label="每个键在干预前后的概率">${bars}</div>
      <p>加权读取值 ${format(dense.output)} → ${format(current.output)}</p>
      <div class="af-trace">${button('goto', 'prob', '定位权重')}${button('goto', 'context', '定位读取值')}</div>`;
  }
  const jumps = ['prob', 'afterSelf', 'afterCross', 'afterFFN'].map(id => {
    const item = tree.records.get(id);
    const names = { prob: '自注意力权重', afterSelf: '自注意力写回', afterCross: '交叉写回', afterFFN: '前馈写回' };
    return button('goto', id, names[id] + '  ' + format(reading(tree, result, item).max));
  }).join('');
  let body = `<h4>各处最大绝对差</h4><div class="af-trace">${jumps}</div>`;
  if (probe) {
    const cols = probe.shape.at(-1);
    const cells = probe.deltas.map((v, i) => {
      const color = v < 0 ? '#226980' : '#b74912';
      const alpha = Math.abs(v) > 1e-12 ? Math.abs(v) / probe.max : 0;
      return `<rect x="${i % cols * 13}" y="${Math.floor(i / cols) * 13}" width="12" height="12" rx="2" fill="#fffef9"/><rect x="${i % cols * 13}" y="${Math.floor(i / cols) * 13}" width="12" height="12" rx="2" fill="${color}" fill-opacity="${alpha}"><title>Δ[${Math.floor(i / cols)}, ${i % cols}] = ${format(v)}</title></rect>`;
    }).join('');
    const prob = ['prob', 'scores', 'scaled', 'crossprob', 'crossscores', 'crossscaled'].includes(n.id);
    body = `<h4>${escape(n.label)} · 最大绝对差 ${format(probe.max)}</h4>
      <div class="af-delta"><svg viewBox="0 0 ${cols * 13} ${probe.deltas.length / cols * 13}" role="img" aria-label="教学张量逐元素差值">${cells}</svg>
        <p>${prob ? '查询 × 键' : '行 × 特征'}<br>蓝减，橙增<br>色深按本图最大值归一<br>≤ 10⁻¹² 留白</p></div>
      <p>坐标 [${probe.coordinate.join(', ')}] 的值从 ${format(probe.a)} 变为 ${format(probe.b)}。</p>` + body;
  } else body = '<p>选中操作没有绑定教学张量。可沿下面的结果定位到实算节点。</p>' + body;
  return heading + body;
}

export function mountExecution(host, { model, context, nodes, instance, runtime }) {
  const spec = paths[model];
  const wan = model === 'wan';
  const abort = new AbortController();
  const expanded = new Set();
  const group = context?.id.includes('CROSS_ATTENTION') ? 'cross' : targets[context?.stageKey] || 'attention';
  const uid = 'atlas-op-' + instance;
  const modules = interventions[model];
  const on = (el, key, fn) => el.addEventListener(key, fn, { signal: abort.signal });
  const get = name => host.querySelector('[data-' + name + ']');
  let tree = executionTree(model);
  let view, selected, runtimeAPI, result, generation = 0, zoom = 1;
  let compact;
  const anchors = [
    ['prompt', '请求输入'], ['encode', '条件编码'], ['entry', '入口与坐标'], ['attention', wan ? '自注意力' : '联合注意力'],
    ...(wan ? [['cross', '交叉注意力']] : []), ['write', '前馈写回'], ['head', '输出与更新'], ['decode', '解码'],
  ];
  host.innerHTML = `<div class="af-toolbar">
      <button type="button" data-flow-exit>← 根图谱</button>
      <strong>${wan ? 'Wan2.2 · D4' : 'H3 · FL2VA'}</strong>
      <label>预测<select data-step>${options(spec.calls)}</select></label>
      <label>主干层<select data-layer>${options(spec.layers)}</select></label>
      <select data-locate aria-label="定位计算阶段"><option value="">沿计算树定位</option>${anchors.map(([id, label]) => `<option value="${id}">${label}</option>`).join('')}</select>
      <button type="button" data-collapse>收拢</button>
      <button type="button" data-lab>实验</button>
      <div class="af-zoom"><button type="button" data-less aria-label="缩小计算图">−</button><button type="button" data-fit aria-label="图宽适配">100%</button><button type="button" data-more aria-label="放大计算图">+</button></div>
      <button type="button" data-svg>导出 SVG</button>
    </div>
    <div class="af-body">
      <div class="af-canvas" data-drawing tabindex="0" aria-label="可滚动计算树"></div>
      <aside class="af-panel" data-panel aria-label="当前操作和干预">
        <div data-explain></div>
        <section class="af-lab">
          <h3>模块实验</h3>
          <p>${wan ? '使用缩小的单层教学块，比较干预前后的张量。' : '单查询读取图文、左右声道和两个视频键。'} 数值来自合成输入，未加载模型权重。</p>
          <div class="af-run">
            <select data-edit aria-label="选择干预">${modules.map(n => `<option value="${n.id}">${n.label}</option>`).join('')}</select>
            <button type="button" data-run>运行对照</button>
          </div>
          <p role="status" data-feedback></p>
          <div data-readout></div>
          <button type="button" data-clear hidden>清除实验</button>
          <details data-trace hidden><summary>核查原始轨迹</summary><div data-observe></div></details>
        </section>
        <div data-neighbors></div>
      </aside>
    </div>
    <div class="af-key"><span>↓ 计算顺序，间距与耗时无关</span><span>箭头从输出指向读取它的操作</span><span>＋ 展开子图</span><span data-scope></span></div>`;
  const drawing = get('drawing');
  const panel = get('panel');
  const feedback = get('feedback');
  const edit = get('edit');
  if (wan && group === 'write') edit.value = 'ffn';
  if (wan && group === 'cross') edit.value = 'text';
  if (wan && context?.id.includes('ROPE')) edit.value = 'rope';

  function locate(id) {
    const n = tree.records.get(id);
    if (!n) return;
    n.parents.forEach(p => expanded.add(p));
    if (n.group && expanded.has(id)) id = n.children[0];
    selected = id;
  }
  function expand(id) {
    const n = tree.records.get(id);
    if (!n?.group) return;
    expanded.add(id);
    const preferred = !wan && id === 'decode' ? 'unpack' : initial[id];
    locate(preferred || n.children[0]);
  }
  function center() {
    const node = view.nodes.get(selected);
    const svg = drawing.firstElementChild;
    const ratio = svg.clientWidth / svg.viewBox.baseVal.width;
    drawing.scrollTop = (node.y + node.height / 2) * ratio - drawing.clientHeight * .44;
    drawing.scrollLeft = Math.max(0, node.x * ratio - drawing.clientWidth / 2);
  }
  function resize() {
    const svg = drawing.firstElementChild;
    const width = Math.min(drawing.clientWidth, 890);
    svg.style.width = Math.round(width * zoom) + 'px';
    get('fit').textContent = Math.round(zoom * 100) + '%';
    get('less').disabled = zoom <= .6;
    get('more').disabled = zoom >= 2;
  }
  function source(n) {
    const topics = nodes.filter(r => r.model === model && r.stageKey === n.stage && r.kind === 'topic');
    const topic = nodes.find(r => r.kind === 'topic' && r.id.endsWith('-' + n.lecture.id)) ||
      (context?.kind === 'topic' && context.stageKey === n.stage && context) || topics[0];
    const note = topic ? `<details><summary>${escape(topic.title)}</summary><p>${escape(topic.summary)}</p>${external(topic.href || topic.sourceHref, '阅读讲义')}</details>` : '';
    return `<div class="af-sources">${note}${external(n.lecture.href, '原文 ' + n.lecture.lines + ' 行')}${external(n.source, '实现来源')}</div>`;
  }
  function inspect(n) {
    if (wan && !result && !get('run').disabled) {
      const path = [n.id, ...n.parents];
      if (path.includes('write')) edit.value = 'ffn';
      else if (path.includes('cross') || n.id === 'text') edit.value = 'text';
      else if (['qrope', 'krope'].includes(n.id)) edit.value = 'rope';
    }
    const trail = n.parents.map(id => button('fold', id, '− ' + tree.records.get(id).label)).join('');
    const path = n.path || (['attention', 'write'].includes(n.stage) && !n.jump && !['before', 'after'].includes(n.id) ? tree.floor.parameterScope : '');
    get('explain').innerHTML = `<div class="af-trail">${trail}</div>
      <p class="af-phase">${escape(n.section)}</p>
      <h2>${escape(n.label)} <small>${escape(n.value)}</small></h2>
      <p class="af-detail">${escape(n.detail)}</p>
      ${path ? `<code>${escape(path)}</code>` : ''}${source(n)}
      ${n.group ? button('expand', n.id, '展开此模块') : n.jump ? button('expand', n.id, '在这里展开') : ''}`;
    const peers = (ids, title, incoming) => {
      if (!ids.length) return '';
      return `<h3>${title}</h3>` + ids.map(id => {
        const rel = view.links.find(l => incoming ? l.to === n.id && l.from === id : l.from === n.id && l.to === id);
        const desc = rel.reads.map(([a, b]) => tree.records.get(a).label + ' → ' + tree.records.get(b).label).join('、');
        return `<button type="button" data-goto="${id}" title="${escape(desc)}">${escape(view.nodes.get(id).label)}</button>`;
      }).join('');
    };
    get('neighbors').innerHTML = peers(n.inputs, '读取自', true) + peers(n.outputs, '交给', false);
    get('scope').textContent = tree.expert + ' · ' + tree.time;
    get('readout').innerHTML = result ? renderReadout(tree, n, result) : '';
    get('clear').hidden = !result;
    const probe = reading(tree, result, n);
    get('trace').hidden = !probe?.id;
    get('trace').open = false;
    get('observe').replaceChildren();
    panel.scrollTop = 0;
  }
  // A changed selection only restyles two bubbles and their incident edges.
  // Keep the SVG and the scroll position stable when reading adjacent values.
  function highlight(focus, align) {
    const prev = drawing.querySelector('[aria-pressed="true"]');
    const next = drawing.querySelector('[data-op="' + selected + '"]');
    const point = view.nodes.get(selected);
    prev?.setAttribute('aria-pressed', 'false');
    next.setAttribute('aria-pressed', 'true');
    const layer = drawing.querySelector('[data-op]');
    for (const path of drawing.querySelectorAll('[data-tracing]')) {
      path.removeAttribute('data-tracing');
      path.setAttribute('marker-end', 'url(#' + uid + '-muted)');
    }
    for (const key of [...point.inputs.map(a => a + '/' + selected), ...point.outputs.map(b => selected + '/' + b)]) {
      const path = drawing.querySelector('[data-read="' + key + '"]');
      path.dataset.tracing = '';
      path.setAttribute('marker-end', 'url(#' + uid + '-active)');
      layer.before(path);
    }
    if (align) center();
    inspect(point);
    if (focus) next.focus({ preventScroll: true });
  }
  function render({ focus = false, align = true } = {}) {
    view = projectExecution(tree, expanded);
    selected = view.owner.get(selected) || selected;
    compact = drawing.clientWidth < 620;
    drawing.innerHTML = drawFigure(tree, view, { experiment: result, uid, small: compact });
    resize();
    highlight(focus, align);
  }
  function resetResult() {
    generation++;
    result = null;
    feedback.textContent = '';
    get('run').disabled = false;
  }
  function move(unit, index) {
    resetResult();
    get(unit).value = index;
    tree = executionTree(model, Number(get('step').value), Number(get('layer').value));
    if (!tree.records.has(selected) || tree.records.get(selected).jump) locate(unit === 'step' ? 'entry' : 'residual');
    render();
  }
  function activate(id) {
    const n = tree.records.get(id);
    if (n.jump) {
      selected = n.id;
      move(n.jump.unit, n.jump.index);
      drawing.querySelector('[data-op="' + selected + '"]').focus({ preventScroll: true });
      return;
    }
    if (n.group) { expand(id); render({ focus: true }); }
    else { selected = id; highlight(true, false); }
  }
  async function experiment() {
    const ticket = ++generation;
    const choice = edit.value;
    get('run').disabled = true;
    feedback.textContent = '正在核验基线与干预结果…';
    try {
      runtimeAPI ||= await import(/* @vite-ignore */ runtime);
      if (ticket !== generation || abort.signal.aborted) return;
      result = runExperiment(runtimeAPI.core, model, choice);
      locate(result.edit.focus);
      feedback.textContent = '已比较 · ' + result.edit.label;
      render();
      panel.scrollTop = get('feedback').offsetTop - 60;
    } catch (error) {
      if (ticket !== generation || abort.signal.aborted) return;
      feedback.textContent = '执行失败，可重试。' + error.message;
    } finally {
      if (ticket === generation) get('run').disabled = false;
    }
  }
  on(get('trace'), 'toggle', () => {
    if (!get('trace').open || !result) return;
    const probe = reading(tree, result, view.nodes.get(selected));
    if (!probe?.id) return;
    const el = get('observe');
    el.id = uid + '-observation';
    const { core, observationUI, snapshots } = runtimeAPI;
    const ui = observationUI.mount({ host: el, core, snapshots, readAccepted: () => result.current, title: '教学块的计算轨迹' });
    ui.focusStep('tensor_computation', probe.id);
    el.querySelectorAll('[id]').forEach(item => { item.id = uid + '-' + item.id; });
  });
  function download() {
    const svg = drawFigure(tree, projectExecution(tree, expanded), { experiment: result, uid, interactive: false });
    const url = URL.createObjectURL(new Blob([svg], { type: 'image/svg+xml;charset=utf-8' }));
    const a = document.createElement('a');
    a.href = url;
    a.download = `${model}-step-${tree.step + 1}-block-${tree.layer}${result ? '-' + result.edit.id : ''}.svg`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
  on(host, 'click', e => {
    const op = e.target.closest('[data-op]');
    if (op) { activate(op.dataset.op); return; }
    const b = e.target.closest('button');
    if (!b) return;
    const d = b.dataset;
    if (d.goto) {
      if (view.nodes.has(d.goto)) { selected = d.goto; highlight(true, true); }
      else { locate(d.goto); render({ focus: true }); }
    }
    if (d.expand) activate(d.expand);
    if (d.fold) { expanded.delete(d.fold); selected = d.fold; render({ focus: true }); }
    if ('collapse' in d) { expanded.clear(); selected = 'encode'; render(); drawing.scrollTop = 0; }
    if ('svg' in d) download();
    if ('lab' in d) {
      panel.scrollTop = edit.closest('section').offsetTop;
      edit.focus({ preventScroll: true });
    }
    if ('more' in d || 'less' in d || 'fit' in d) {
      zoom = 'fit' in d ? 1 : Math.min(2, Math.max(.6, Math.round((zoom + ('more' in d ? .2 : -.2)) * 10) / 10));
      resize(); center();
    }
    if ('run' in d) experiment();
    if ('clear' in d) { resetResult(); render(); get('run').focus({ preventScroll: true }); }
  });
  on(drawing, 'keydown', e => {
    if (e.target.dataset.op && (e.key === 'Enter' || e.key === ' ')) {
      e.preventDefault();
      activate(e.target.dataset.op);
    }
  });
  for (const key of ['step', 'layer']) on(get(key), 'change', e => move(key, Number(e.target.value)));
  on(edit, 'change', () => {
    const choice = edit.value;
    resetResult();
    render({ align: false });
    edit.value = choice;
    panel.scrollTop = edit.closest('section').offsetTop;
  });
  on(get('locate'), 'change', e => {
    if (!e.target.value) return;
    const id = e.target.value;
    if (tree.records.get(id).group) expand(id);
    else locate(id);
    e.target.value = '';
    render();
  });
  const observer = new ResizeObserver(() => {
    if (!drawing.clientWidth) return;
    if (compact !== (drawing.clientWidth < 620)) render();
    else resize();
  });
  expand(group);
  if (context?.id.includes('ROPE')) locate('qrope');
  render();
  get('flow-exit').focus({ preventScroll: true });
  observer.observe(drawing);
  return { destroy() { abort.abort(); observer.disconnect(); } };
}
