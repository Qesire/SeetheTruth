import { executionTree, projectExecution, paths } from './atlas-execution.js';
import { createFolio } from './atlas-folio.js';
import { readingSlot } from './atlas-resources.js';
import { drawFigure, escape, format, reading } from './atlas-figure.js';
import { interventions, runExperiment } from './atlas-experiment.js';
import { createSurface } from './atlas-surface.js';
import { createTimingControl, projectionSample, timingMenu, timingStrip } from './atlas-timing-control.js';
import { projectTiming, sameTiming } from './atlas-durations.js';
import { mathById, structures, structureURL, executionSearch, replaceExecution } from './atlas-math.js';
import { projectMathematics, mathAt } from './atlas-projection.js';
import { handoffs, timeLabel, timeSpans } from './atlas-time.js';
import { renderStructure, createReader } from './atlas-reader.js';
import { trailFor } from './atlas-trails.js';
import { createClosureView } from './atlas-closure-view.js';
import { continuityWindow } from './atlas-continuity.js';
import { bindDepth, stackMap } from './atlas-stack-map.js';
import { valueLife } from './atlas-values.js';
import { drawObservation } from './atlas-observation.js';
import { renderDock } from './atlas-dock.js';
import { drawMicro } from './atlas-micro-figure.js';
import { createInstructionPanel, microStamp } from './atlas-micro-panel.js';
import { historyHops, historyStep, instructions } from './atlas-instructions.js';
import { retainedAt, retainedIn, retainedMarkup } from './atlas-retained.js';
import { createPlayback } from './atlas-play.js';

const targets = { encode: 'encode', entry: 'entry', attention: 'attention', write: 'write', loop: 'head', decode: 'decode' };
const initial = { encode: 'vae', entry: 'patch', attention: 'q', cross: 'crossq', write: 'up', head: 'vhead', decode: 'decode0' };
const button = (key, id, label) => `<button type="button" data-${key}="${id}">${escape(label)}</button>`;
const options = count => Array.from({ length: count }, (_, i) => `<option value="${i}">${i + 1} / ${count}</option>`).join('');
const external = (url, title) => url && /^(https?:\/\/|\/(?!\/)|\.\.?\/)/.test(url) ?
  `<a href="${escape(url)}" target="_blank" rel="noreferrer">${escape(title)} ↗</a>` : '';

function renderReadout(tree, n, result) {
  const probe = reading(tree, result, n);
  const heading = `<p class="af-scope">${escape(result.scope)} · 已复跑</p>`;
  const figure = drawObservation(result.shape,n.id);
  if (result.padding) {
    const {rows,n:capacity,m}=result.padding;
    const {before,after,z,total,share}=rows[0];
    const effect=m===capacity?'没有补位，八行读出均保持。':
      `第 1 行分母从 ${format(z)} 变为 ${format(total)}。补位分走 ${format(100*share)}% 的权重，分子保持。`;
    return heading+`<h4>第 1 行读出 ${format(before)} → ${format(after)}</h4>
      ${figure}<p>${effect}</p>
      <div class="af-trace">${button('goto','kPacked','截取 K')}${button('goto','vPacked','截取 V')}${button('goto','prob','查分母')}${button('goto','context','看读出')}</div>
      <details><summary>复算这 8 行</summary>
        <p>奇数行查询为 (1, 0)，偶数行为 (0, 1)。有效键均为 (√2 ln 2, 0)，值为 1 至 ${m}。先只传有效键值，再把两者补零到 8 行后全部传入。查询保持不变。</p>
        <p>除以 √2 后，有效键的指数权重在奇数行是 2，在偶数行是 1。补零键的指数权重均为 1。用解析结果逐行核对分母和读出，并通过在线注意力引擎复跑。此对照只改变可读范围。</p>
      </details>`;
  }
  if (result.demo) {
    const { dense, current, rows } = result.demo;
    const bars = rows.map(row => `<div class="af-pair"><span>${row.id}</span><div>
        <i style="width:${100 * row.denseProb}%"></i><i style="width:${100 * row.currentProb}%"></i>
      </div><span>${(100 * row.denseProb).toFixed(1)} → ${(100 * row.currentProb).toFixed(1)}%</span></div>`).join('');
    return heading + `<h4>音频份额 ${format(dense.audioShare)} → ${format(current.audioShare)}</h4>
      <p>两条音频边的质量合计仍为 4。删除 V:1 后，共同分母从 ${format(dense.denominator)} 降到 ${format(current.denominator)}。</p>
      ${figure}<p>三种份额相加为 1。越靠近某个顶点，该组份额越大。这里的图文只有一个键，没有独立的参考帧键。</p>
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
  const steps = result.shape.rows.map(r=>button('measure',r.id,r.label)).join('');
  return heading + `<h4>扰动沿哪几行继续传播？</h4>${figure}
    <p>色阶按每行六个特征中最大的绝对差分档，从浅到深。点下方位置查看该处张量。</p>
    <div class="af-trace">${steps}</div>` + body;
}

export function mountExecution(host, { model, context, nodes, instance, runtime, readings, base, switchModel, readOther, readingTrail }) {
  const spec = paths[model];
  const wan = model === 'wan';
  const abort = new AbortController();
  const expanded = new Set();
  const group = context?.id.includes('CROSS_ATTENTION') ? 'cross' : targets[context?.stageKey] || 'attention';
  const uid = 'atlas-op-' + instance;
  const modules = interventions[model];
  const on = (el, key, fn) => el.addEventListener(key, fn, { signal: abort.signal });
  const get = name => host.querySelector('[data-' + name + ']');
  const opening = mathById.get(context?.math);
  const at = (value, limit) => Number.isInteger(value) && value >= 0 && value < limit ? value : 0;
  let tree = executionTree(model, at(context?.step, spec.calls), at(context?.layer, spec.layers),
    {fused:context?.fused || (context?.variant==='fused' && !context?.op?.startsWith('refine'))});
  let view, math, selected, runtimeAPI, result, generation = 0;
  let timing=context?.timing?projectionSample(tree,context.timing):null;
  let compact, guide;
  let nextLine=context?.line, nextVariant=context?.variant;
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
      <select data-math-index aria-label="定位数学结构"><option value="">数学结构</option>${structures.map(n => `<option value="${n.id}">${n.name}</option>`).join('')}</select>
      <button type="button" data-collapse>收拢</button>
      <button type="button" data-lab>实验</button>
      <button type="button" data-wheel-mode aria-pressed="true" title="滚轮缩放，拖动平移。点此切到滚动浏览">滚轮缩放</button>
      <div class="af-zoom"><button type="button" data-less aria-label="缩小计算图">−</button><button type="button" data-fit aria-label="图宽适配">100%</button><button type="button" data-more aria-label="放大计算图">+</button></div>
      <button type="button" data-svg>导出 SVG</button>
    </div>
    <div class="af-body">
      <div class="af-stage">
        <div class="af-clock">
          <button type="button" data-prev-op aria-label="上一个操作">←</button>
          <div class="af-time">
            <div><strong data-stamp></strong><span data-count></span></div>
            <input type="range" data-clock min="1" step="1" max="${tree.clock.total}" aria-label="按逻辑次序定位操作" />
            <span class="af-live-track" aria-hidden="true"><i data-value-span hidden></i></span>
          </div>
          <button type="button" data-next-op aria-label="下一个操作">→</button>
          <button type="button" data-play-source hidden>▶ 本段</button>
          <button type="button" data-timing aria-pressed="false" aria-expanded="false" title="打开实测缩微标尺">时标</button>
          <div class="af-levels" role="group" aria-label="缩放层级">
            <button type="button" data-overview title="查看共享主干和层间差异书签">总览</button>
            <button type="button" data-continuity title="相邻三层中各模态的延续">跨层</button>
            <button type="button" data-semantic title="查看数学结构，再点返回操作">数学</button>
            <button type="button" data-op-level title="放到当前操作">操作</button>
            <button type="button" data-inside title="展开源码求值、搬运与读写，再点返回操作">源码</button>
          </div>
        </div>
        <div class="af-fields" data-outlines aria-label="闭包图层"></div>
        <div class="af-diagram">${timingStrip}
          <div class="af-canvas" data-drawing data-wheel-zoom="true" tabindex="0" aria-label="计算图。指向气泡或连线，用滚轮或双指放大展开，缩小合并。拖动平移。按住 Ctrl 加滚轮始终可缩放，左右方向键逐项移动。点线锁定，左右方括号切换连线，Home 到起点，End 到终点，Esc 取消。"></div>
        </div>
        ${timingMenu}
        <dialog class="af-repeat" data-repeat-dialog aria-label="选择归并区间中的执行位置">
          <form method="dialog">
            <strong data-repeat-title></strong>
            <p data-repeat-caption></p>
            <label>定位到<select data-repeat-choice></select></label>
            <button type="submit" value="open">查看</button>
            <button type="submit" value="cancel">取消</button>
          </form>
        </dialog>
      </div>
      <aside class="af-panel" data-panel aria-label="当前操作和干预">
        <details class="af-interval" data-interval hidden>
          <summary data-interval-summary></summary>
          <p data-interval-text></p>
        </details>
        <div class="af-side-top">
          <details class="af-retained" data-retained hidden>
            <summary>此处还要保留哪些值</summary>
            <div data-retained-list></div>
          </details>
          <button type="button" data-open-volume title="阅读完整讲义并同步计算图">全文跟读</button>
          <button type="button" data-read-jump aria-label="阅读当前操作的讲义">讲义 ↓</button>
          <button type="button" data-lab-jump aria-label="定位到模块实验">实验 ↓</button>
        </div>
        <div data-micro-panel hidden></div>
        <div data-guide hidden></div>
        <div data-boundaries hidden></div>
        <div data-structure></div>
        <div data-explain></div>
        <div data-handoffs></div>
        <div data-usage hidden></div>
        <section class="af-lab">
          <h3>模块实验</h3>
          <p>${wan ? '用教学块或单头注意力比较干预前后的读出。' : '单查询读取图文、左右声道和两个视频键。'} 数值来自合成输入，未加载模型权重。</p>
          <div class="af-run">
            <select data-edit aria-label="选择干预">${modules.map(n => `<option value="${n.id}">${n.label}</option>`).join('')}</select>
            <button type="button" data-run>运行对照</button>
          </div>
          <label class="af-pad-control" data-pad-control hidden>有效键值行数 M
            <select data-pad-count>${Array.from({length:8},(_,i)=>`<option ${i===5?'selected':''}>${i+1}</option>`).join('')}</select> / 8
          </label>
          <p role="status" data-feedback></p>
          <div data-readout></div>
          <button type="button" data-clear hidden>清除实验</button>
          <details data-trace hidden><summary>核查原始轨迹</summary><div data-observe></div></details>
        </section>
        <div data-neighbors></div>
      </aside>
      <aside data-folio class="ar-folio" aria-label="讲义全文与计算图联动" hidden></aside>
    </div>
    <div class="af-key"><span data-axis-caption>↓ 逻辑次序 τ · 组内按求值先后错开 · // 折叠</span><span class="af-life-key">■ 产生　● 读取　○ 已折叠</span><span title="悬停追踪 · 点线锁定 · [ ] 换线 · Esc 取消 · Ctrl + 滚轮缩放">点线锁定 · [ ] 换线</span><span data-scope></span></div>`;
  const drawing = get('drawing');
  const panel = get('panel');
  const updateInstruction = createInstructionPanel(get('micro-panel'));
  const feedback = get('feedback');
  const edit = get('edit');
  const paddingOps=new Set(['validLength','patch','qPacked','kPacked','vPacked','scores','prob','context']);
  const updatePadding=()=>{get('pad-control').hidden=!wan||edit.value!=='padding';};
  const structure = get('structure');
  const readEssay = createReader(base, abort.signal);
  const readOperation = readingSlot(readings, abort.signal);
  let bookmark = context?.bookmark;
  let readingPlace;
  const folio=createFolio(get('folio'),{
    base,model,signal:abort.signal,readings,swap:readOther,trail:readingTrail,
    point:()=>tree.records.get(selected),
    neighbors() {
      const n=view.nodes.get(selected);
      const peers=ids=>ids.map(id=>view.nodes.get(id)).filter(Boolean)
        .sort((a,b)=>Math.abs(n.tick-a.tick)-Math.abs(n.tick-b.tick));
      return {inputs:peers(n.inputs),outputs:peers(n.outputs)};
    },
    address:()=>{
      const point=view.nodes.get(selected);
      if(point) updateAddress(point,mathAt(math,point).family);
    },
    visit(id) {
      playback.stop();
      const old=tree.records.get(selected);
      if (!['request','decode'].includes(old?.zone)) readingPlace={step:tree.step,layer:tree.layer};
      if (surface.level!=='ops') surface.setZoom(1,null,false,true);
      const target=tree.records.get(id);
      if (!target) return;
      if (!['request','decode'].includes(target.zone) && readingPlace &&
          (tree.step!==readingPlace.step || tree.layer!==readingPlace.layer)) {
        jumpTo({...readingPlace,id});
      } else showOperation(id);
    },
    leave(lab) {
      const n=view.nodes.get(selected);
      inspect(n);
      showTime(n);
      describeStructure(n);
      const target=lab?edit:get('open-volume');
      panel.scrollTop=lab?edit.closest('section').offsetTop:0;
      target.focus({preventScroll:true});
    },
  });
  const surface = createSurface(drawing, {
    uid, signal: abort.signal,
    start: context?.level==='stack' ? .2 : context?.level==='source' ? 1.54 :
      context?.level==='continuity' ? .38 : opening && context?.level!=='ops' ? .62 : 1,
    refine(n,position) {
      if (position) jumpTo(position);
      else if (n.jump || n.group) jumpTo(tree.clock.at(n.first));
      else { selected=n.id; highlight(false,false); }
    },
    fold(id) {
      expanded.delete(id);
      selected=id;
      render();
    },
    change(z, level) {
      const percent = Math.round(z * 100) + '%';
      if (get('fit').textContent !== percent) get('fit').textContent = percent;
      get('less').disabled = z <= .2;
      get('more').disabled = z >= 2;
      if (drawing.dataset.level !== level) {
        const previous = drawing.dataset.level;
        drawing.dataset.level = level;
        get('overview').setAttribute('aria-pressed', String(level === 'stack'));
        get('op-level').setAttribute('aria-pressed', String(level === 'ops'));
        get('semantic').setAttribute('aria-pressed', String(level === 'math'));
        get('continuity').setAttribute('aria-pressed', String(level === 'continuity'));
        const inside=level==='source';
        get('play-source').hidden=!inside;
        get('inside').setAttribute('aria-pressed',String(inside));
        get('axis-caption').textContent=inside?'↓ 源码求值次序 · 同高来自一次拆分 · 虚线按需执行':
          level==='stack'?'↓ 主路径 · 虚线引出位置书签':
          level==='continuity'?'↓ 跨层延续 · // 折叠':'↓ 逻辑次序 τ · 组内按求值先后错开 · // 折叠';
        if (previous) {
          const n=view.nodes.get(selected);
          // A change between two concrete views does not change the
          // selected operation, its lifetime or the surrounding essay.
          const sameOp = previous==='ops' && inside || previous==='source' && level==='ops';
          if (sameOp) updateAddress(n,mathAt(math,n).family);
          showTime(n,sameOp);
          if (!sameOp) describeStructure(n);
          panel.scrollTop=0;
        }
      }
    },
  });
  const fields = createClosureView({
    bar: get('outlines'), box: get('boundaries'), surface, initial: context?.field, compare: context?.compare,
    signal: abort.signal, change: () => describeStructure(view.nodes.get(selected)),
  });
  const ruler=createTimingControl(host,{
    surface,signal:abort.signal,state:()=>({tree,timing}),
    apply(record) {
      const local=surface.level==='source';
      const jump=record?.example && (!record.byOp.has(selected) || ['continuity','stack'].includes(surface.level));
      // A sparse import may only cover a leaf hidden in a folded module.
      // Open that leaf instead of attributing its time to the entire group.
      const folded=record?.site==='ops' && !projectTiming(record,surface.sheet).size;
      if(jump) locate('q');
      else if(folded) locate(record.events[0].ops[0]);
      else if(local) { nextLine=surface.instruction.id; nextVariant=surface.source.variant; }
      timing=record;
      render();
      if(jump) surface.setZoom(1.54,null,false,true);
      else if(folded) surface.setZoom(1,null,false,true);
    },
    visit(event) {
      playback.stop();
      if(surface.level==='source') chooseLine(event.ids[0]);
      else {
        locate(event.ops[0]);
        if(view.nodes.has(selected)) highlight(false,true);
        else render();
      }
    },
  });
  get('step').value = tree.step;
  get('layer').value = tree.layer;
  if (wan && group === 'write') edit.value = 'ffn';
  if (wan && group === 'cross') edit.value = 'text';
  if (wan && context?.id.includes('ROPE')) edit.value = 'rope';

  function locate(id) {
    const n = tree.records.get(id);
    if (!n) return;
    n.parents.forEach(p => expanded.add(p));
    // A DeepStack bookmark should land on the actual tapped result, not
    // a wire which appears to have come from the final visual layer.
    if (n.reads?.some(r=>tree.records.get(r).unit?.stack==='vision') && n.parents.includes('language')) {
      expanded.add('vision');
    }
    if (n.group && expanded.has(id)) {
      locate(n.children[0]);
      return;
    }
    selected = id;
  }
  function expand(id) {
    const n = tree.records.get(id);
    if (!n?.group) return;
    expanded.add(id);
    const preferred = !wan && id === 'decode' ? 'unpack' : initial[id];
    locate(preferred || n.children[0]);
  }
  function describeStructure(n) {
    const abstract = surface.abstract;
    const node = mathAt(math, n);
    get('math-index').value = node.family;
    updateAddress(n,node.family);
    if (folio.active) return;
    const previous = structure.querySelector('[data-chapter="' + node.family + '"] [data-article][data-loaded]');
    structure.innerHTML = renderStructure(tree, math, n, abstract, base);
    if (previous && !previous.hidden) {
      structure.querySelector('[data-article]').replaceWith(previous);
      const button = structure.querySelector('[data-essay]');
      button.setAttribute('aria-expanded', 'true');
      button.textContent = '收起推导';
    }
    if (abstract) get('explain').before(structure);
    else get('handoffs').after(structure);
    updateGuide();
  }
  function updateAddress(n,family) {
    // A copied address reopens the same occurrence, even when a formula
    // has several applications. Other query parameters belong to the page.
    const q=new URLSearchParams(executionSearch(location));
    const reading=folio.location;
    if (!surface.abstract && surface.level!=='source' && !fields.active && !q.has('math') && !timing?.example && !reading) return;
    if (reading) {
      q.set('book',reading.id);
      q.set('at',String(reading.line));
    } else if(!folio.active) {
      q.delete('book');
      q.delete('at');
    }
    const params = new URLSearchParams(structureURL('', model, family, tree.step, tree.layer, n.id));
    params.forEach((value, key) => q.set(key, value));
    if (surface.level === 'math') q.delete('level');
    else q.set('level', surface.level);
    if (surface.level==='source') {
      q.set('line',surface.instruction.id);
      q.set('variant',surface.source.variant);
    } else {
      q.delete('line');
      q.delete('variant');
    }
    if (tree.fused) q.set('qkv','fused');
    else q.delete('qkv');
    if (timing?.example) q.set('timing',timing.clock);
    else q.delete('timing');
    if (fields.active) q.set('field', fields.active);
    else q.delete('field');
    if (fields.comparison) q.set('compare', fields.comparison);
    else q.delete('compare');
    replaceExecution(q);
  }
  function startGuide(key) {
    const item = mathById.get(key);
    const points = trailFor(tree, key);
    guide = { key, points, index: 0 };
    const box = get('guide');
    box.hidden = false;
    box.innerHTML = `<div class="af-math-card af-guide" data-chapter="${key}" style="--ink-math:${item.color};--tint-math:${item.tint}">
      <div class="af-math-name"><strong>${item.name} · 图上跟读</strong>${button('stop-guide', '', '结束')}</div>
      <div class="af-steps">${points.map((p, i) => `<button type="button" data-guide-at="${i}" aria-label="${i+1} · ${escape(p.title)}">${i+1}</button>`).join('')}</div>
      <h3 data-landmark></h3><p data-reason></p>
      <div class="af-options">${button('guide-prev', '', '上一处')}${button('guide-next', '', '下一处')}
        <button type="button" data-read-proof="${key}">全文跟读</button>
        <button type="button" data-essay="${key}" aria-expanded="false">展开推导</button></div>
      <div class="af-essay" data-article hidden></div></div>`;
    visit(0);
  }
  function visit(index) {
    const point = guide?.points[index];
    if (!point) return;
    guide.index = index;
    jumpTo(point);
  }
  function updateGuide() {
    if (!guide) return;
    const { points, index } = guide;
    const point = points[index];
    const here = point.index === tree.records.get(selected).first && point.id === selected;
    for (const b of get('guide').querySelectorAll('[data-guide-at]'))
      b.setAttribute('aria-pressed', String(here && Number(b.dataset.guideAt) === index));
    get('landmark').textContent = (index + 1) + ' / ' + points.length + '　' + point.title;
    get('reason').textContent = here ? point.hint : '正在查看其他操作。点序号可以回到这条路径。';
    get('guide-prev').disabled = !index;
    get('guide-next').disabled = here && index === points.length - 1;
    get('guide-next').textContent = here ? '下一处' : '返回此处';
    get('guide-next').dataset.index = index + Number(here);
  }
  function adjacent(n, forward) {
    if (n.group || n.jump) return tree.clock.at(forward ? n.first : n.last);
    return tree.clock.at(n.first + (forward ? 1 : -1));
  }
  function showLife(n) {
    const span = get('value-span'), box = get('usage');
    box.hidden = span.hidden = true;
    span.parentElement.removeAttribute('title');
    box.replaceChildren();
    if (n.group || n.jump) return;
    const life = valueLife(tree,n);
    const { birth, first, last, count, groups } = life;
    const destination = point => {
      const name = tree.records.get(point.id).label;
      if (point.zone === 'request') return name;
      if (point.zone === 'decode') return '解码 · '+name;
      const where = '预测 '+(point.step+1)+(point.zone==='block'?' · 层 '+(point.layer+1):'');
      return where+' · '+name;
    };
    const anchor = (p,title) => button('value-at',p.index,title+'　'+(p.index+1)+' · '+destination(p));
    const description = count ? '产生于 '+(birth.index+1)+' · 被直接读取 '+count+' 次'
      : ['rgb','delivery'].includes(n.id) ? '在此交付输出' : '这条路径没有后续读取';
    const summary = count ? anchor(first,count>1?'首读':'读者') + (count>1 ? anchor(last,'末读'):'') : '';
    const sites = groups.map(g=> (g.count>1 ? anchor(g.first,'首处') + anchor(g.last,'末处') +
      `<p>${escape(tree.records.get(g.id).label)}共读取 ${g.count} 次</p>` : anchor(g.first,'读者'))).join('');
    const details = life.inputs.map(p=>anchor(p,'来源')).join('') + (count>2 ? sites : '');
    box.hidden = false;
    box.innerHTML = `<section class="af-usage" data-value="${n.id}" data-read-count="${count}"><strong>${escape(n.label)} · 值的寿命</strong>
      <p>${description}</p>${summary}
      <details><summary>核对读取位置</summary>${details}
        <p>序号按依赖排列。末读表示此后没有操作直接读取这个版本。间接影响可以沿后续状态继续传播，显存释放时刻由实现决定。</p>
      </details></section>`;
    if (!last) return;
    span.hidden = false;
    span.style.left = 100*birth.index/(tree.clock.total-1)+'%';
    span.style.width = 100*(last.index-birth.index)/(tree.clock.total-1)+'%';
    span.parentElement.title = '当前值的可读区间 '+(birth.index+1)+'–'+(last.index+1);
  }
  function showRetained(n) {
    const section=get('retained');
    section.hidden=surface.abstract || !!n.group || !!n.jump;
    if (!section.open || section.hidden) return;
    const cut=surface.level==='source'?retainedIn(surface.source,surface.instruction):retainedAt(tree,tree.clock.at(n.first));
    const host=get('retained-list');
    host.innerHTML=retainedMarkup(cut);
    host.scrollTop=0;
  }
  on(get('retained'),'toggle',()=>showRetained(view.nodes.get(selected)));
  function showTime(n, local=false) {
    ruler.sync();
    const { clock } = tree;
    const spans = timeSpans(tree, n.members);
    const label = ([a,b]) => a === b ? String(a + 1) : (a + 1) + '–' + (b + 1);
    const range = label(spans[0]) + (spans.length > 1 ? '…' : '');
    const micro=surface.level==='source';
    const detail=n.parallel&&n.parallel[0]!=='prompt'?(n.fused?' · 同次输出':
      ' · 组内 '+(n.parallel.indexOf(n.finish)+1)+'/'+n.parallel.length):'';
    const basis='τ '+(n.tick+1)+detail;
    if (!folio.active) updateInstruction(tree,micro ? surface.source : null,micro ? surface.instruction : null);
    get('stamp').textContent = basis+'  ·  '+(micro?microStamp(surface.instruction):timeLabel(tree,n)+(n.group || n.jump ? '' : ' · ' + n.label));
    get('stamp').title = get('stamp').textContent;
    if (!folio.active) showRetained(n);
    if (!local) showLife(n);
    get('count').textContent = range + ' / ' + clock.total;
    get('count').title = '逐项序号 ' + spans.map(label).join('、') + '。同组内按源码求值次序错开，分数表示图上的相对位置。';
    get('clock').value = n.first + 1;
    get('clock').setAttribute('aria-valuetext', timeLabel(tree, n) + ' · ' + n.label);
    for (const [button, point] of [[get('prev-op'), adjacent(n, false)], [get('next-op'), adjacent(n, true)]]) {
      button.disabled = !point;
      if (micro) {
        const step=nextInstruction(button===get('next-op'));
        button.disabled=!step;
        button.title=step?.label||'已到边界';
        continue;
      }
      button.title = point ? (n.group || n.jump ? '进入范围 · ' : '') + tree.records.get(point.id).label +
        ' · 逻辑顺序，与耗时无关' : '已到边界';
    }
    if (local || folio.active) return;
    const links = handoffs(tree, n.id);
    get('handoffs').innerHTML = links.map((link, i) =>
      `<button type="button" data-handoff="${i}">${link.label} → ${escape(tree.records.get(link.id).label)}</button>`).join('');
  }
  function jumpTo(point) {
    if (!point) return;
    const same = tree.step === point.step && tree.layer === point.layer;
    if (!same) {
      resetResult();
      tree = executionTree(model, point.step, point.layer,tree);
      get('step').value = tree.step;
      get('layer').value = tree.layer;
    }
    locate(point.id);
    if (same && view.nodes.has(selected)) highlight(false, true);
    else render();
  }
  function enterStructure(key) {
    const item = mathById.get(key);
    if (!item) return;
    showOperation(item[model]);
    surface.setZoom(.62);
  }
  function showOperation(id, focus = false) {
    if (!tree.records.has(id)) return;
    locate(id);
    if (view.nodes.has(selected)) highlight(focus, true);
    else render({ focus });
  }
  function source(n) {
    const topics = nodes.filter(r => r.model === model && r.stageKey === n.stage && r.kind === 'topic');
    const topic = nodes.find(r => r.kind === 'topic' && r.id.endsWith('-' + n.lecture.id)) ||
      (context?.kind === 'topic' && context.stageKey === n.stage && context) || topics[0];
    const note = topic ? `<details><summary>${escape(topic.title)}</summary><p>${escape(topic.summary)}</p>${external(topic.href || topic.sourceHref, '阅读讲义')}</details>` : '';
    return `<div class="af-sources">${note}${external(n.lecture.href, '原文 ' + n.lecture.lines + ' 行')}${external(n.source, '实现来源')}</div>`;
  }
  function inspect(n) {
    get('scope').textContent = n.zone==='request'?'首次预测之前 · 每个请求一次':
      n.zone==='decode'?'最后一次更新之后 · 解码输出':tree.expert + ' · ' + tree.time;
    // The complete reader replaces the inspector. Materialize its guide,
    // equations and lab controls once for the final selection on return.
    if (folio.active) return;
    if (wan && !result && !get('run').disabled) {
      const path = [n.id, ...n.parents];
      if (path.includes('write')) edit.value = 'ffn';
      else if (path.includes('cross') || n.id === 'text') edit.value = 'text';
      else if (['qrope', 'krope'].includes(n.id)) edit.value = 'rope';
      else if (['validLength','qPacked','kPacked','vPacked'].includes(n.id)) edit.value = 'padding';
    }
    updatePadding();
    const trail = n.parents.map(id => button('fold', id, '− ' + tree.records.get(id).label)).join('');
    const path = n.path || (['attention', 'write'].includes(n.stage) && !n.jump && !['before', 'after'].includes(n.id) ? tree.floor.parameterScope : '');
    get('explain').innerHTML = `<div class="af-trail">${trail}</div>
      <p class="af-phase">${escape(n.section)}</p>
      <h2>${escape(n.label)} <small>${escape(n.value)}</small></h2>
      <p class="af-detail">${escape(n.detail)}</p>
      <div class="ar-reading" data-operation-reading tabindex="-1" role="region" aria-label="随图讲义" hidden></div>
      ${renderDock(tree,n)}
      ${wan && paddingOps.has(n.id) && !result?.padding?button('domain-run','padding','试算补零行的影响'):''}
      ${path ? `<code>${escape(path)}</code>` : ''}${source(n)}
      ${n.group ? button('expand', n.id, '展开此模块') : n.jump ? button('expand', n.id, '在这里展开') : ''}`;
    readOperation(get('operation-reading'), n.id, {
      model, point: n, ...(bookmark ? { bookmark } : {}),
      label: id => tree.records.get(id)?.label,
      open(_model, _id, position) { folio.resume(position); },
      jump(_model, id, position) {
        bookmark = position;
        if (tree.records.get(id).group) expanded.delete(id);
        showOperation(id, true);
        if (surface.abstract) surface.setZoom(1);
      },
    });
    bookmark = null;
    const peers = (ids, title, incoming) => {
      if (!ids.length) return '';
      return `<h3>${title}</h3>` + ids.map(id => {
        const rel = view.links.find(l => incoming ? l.to === n.id && l.from === id : l.from === n.id && l.to === id);
        const desc = rel.reads.map(([a, b]) => tree.records.get(a).label + ' → ' + tree.records.get(b).label).join('、');
        return `<button type="button" data-goto="${id}" title="${escape(desc)}">${escape(view.nodes.get(id).label)}</button>`;
      }).join('');
    };
    get('neighbors').innerHTML = peers(n.inputs, '读取自', true) + peers(n.outputs, '交给', false);
    get('readout').innerHTML = result ? renderReadout(tree, n, result) : '';
    get('clear').hidden = !result;
    const probe = reading(tree, result, n);
    get('trace').hidden = !probe?.id;
    get('trace').open = false;
    get('observe').replaceChildren();
  }
  // Request and decode nodes are unique. Opening one by name or by a
  // wire should show the same boundary as stepping to it on the clock.
  function atBoundary() {
    const op=tree.records.get(selected);
    if (op?.zone!=='request' && op?.zone!=='decode') return false;
    const {step,layer}=tree.clock.at(op.first);
    if (tree.step===step && tree.layer===layer) return false;
    resetResult();
    tree=executionTree(model,step,layer,tree);
    get('step').value=step;
    get('layer').value=layer;
    return true;
  }
  function highlight(focus, align) {
    if (atBoundary() || view.nodes.get(selected)?.run || (view.pivot && view.pivot!==selected) ||
        [...expanded].some(id=>view.nodes.has(id))) {
      return render({focus,align:true});
    }
    const point = view.nodes.get(selected);
    // Both columns are ready before either one commits scroll or focus.
    surface.mark(point,focus,align,nextLine,nextVariant,()=>{
      nextLine=null;
      nextVariant=null;
      inspect(point);
      showTime(point);
      fields.update(tree,point);
      describeStructure(point);
      folio.fromGraph(tree.records.get(point.id),focus);
    });
    panel.scrollTop=0;
  }
  function render({ focus = false, align = true, peer } = {}) {
    playback.stop();
    atBoundary();
    view = projectExecution(tree, expanded, selected, peer);
    math = projectMathematics(tree);
    selected = view.owner.get(selected) || selected;
    compact = drawing.clientWidth < 620;
    if(timing && !sameTiming(timing,tree)) timing=null;
    surface.mount(tree, view, math, result, compact,timing);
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
    tree = executionTree(model, Number(get('step').value), Number(get('layer').value),tree);
    const op=tree.records.get(selected);
    if (!op || op.jump || op.zone==='request' || op.zone==='decode') locate(unit === 'step' ? 'clock' : 'residual');
    render();
  }
  const repeatDialog=get('repeat-dialog');
  on(repeatDialog,'close',()=>{
    if (repeatDialog.returnValue!=='open') return;
    const target=tree.records.get(get('repeat-choice').value);
    if (!target) return;
    if (target.jump) { selected=target.id; move(target.jump.unit,target.jump.index); }
    else showOperation(target.id,true);
    drawing.querySelector('[data-live=true] [aria-pressed=true]')?.focus({preventScroll:true});
  });
  function activate(id,event) {
    const run=view.nodes.get(id);
    if (run?.run) {
      get('repeat-title').textContent=run.label;
      get('repeat-caption').textContent=run.run.stack==='step' ?
        '每次预测重新装配输入，读入上一步更新的潜变量。' : '结构相同的相邻层共用一个图形。每层保留自己的参数和读写位置。';
      get('repeat-choice').replaceChildren(...run.members.map(key=>new Option(tree.records.get(key).label,key)));
      repeatDialog.returnValue='';
      repeatDialog.showModal();
      return;
    }
    const n = tree.records.get(id);
    if (n.jump) {
      selected = n.id;
      move(n.jump.unit, n.jump.index);
      drawing.querySelector('[data-live=true] [aria-pressed=true]').focus({ preventScroll: true });
      return;
    }
    if (n.group) surface.reflow(id,()=>{ expand(id); render({focus:true}); },true,event);
    else { locate(id); highlight(true, false); }
  }
  function activateMath(id,event) {
    const node = math.nodes.get(id);
    const same = mathAt(math, view.nodes.get(selected)).id === id;
    if (same && node.jump && tree.records.get(selected).jump) { activate(selected); return; }
    if (!same) showOperation(node.focus,true);
    else surface.openAt(1,event,()=>{
      if (tree.records.get(selected).group) showOperation(node.focus,true);
    });
  }
  function activateJourney(id) {
    const target = surface.journey(id);
    if (!target) return;
    fields.select(target.field);
    jumpTo({ ...target, id: target.op });
  }
  bindDepth(drawing,abort.signal,index=>move('layer',index));
  function activateStack(id,event) {
    const target=surface.sheet.nodes.get(id);
    if (!target) return;
    surface.openAt(1,event,()=>{
      if (!target.members?.includes(selected)) jumpTo(tree.clock.at(target.index));
      else if (tree.records.get(selected)?.jump) jumpTo(tree.clock.at(tree.records.get(selected).first));
      drawing.focus({preventScroll:true});
    });
  }
  async function experiment() {
    const ticket = ++generation;
    const choice = edit.value;
    const count = Number(get('pad-count').value);
    get('run').disabled = true;
    const current = () => ticket === generation && !abort.signal.aborted;
    feedback.textContent = '正在核验基线与干预结果…';
    try {
      runtimeAPI ||= await runtime.get(message => {
        if (current()) feedback.textContent = message || '正在核验基线与干预结果…';
      });
      if (!current()) return;
      result = runExperiment(runtimeAPI.core, model, choice, count);
      locate(result.edit.focus);
      feedback.textContent = '已比较 · ' + result.edit.label;
      render();
      if (surface.level!=='ops') surface.setZoom(1,null,false);
      panel.scrollTop = panel.clientHeight>570 ? edit.closest('section').offsetTop-10
        : result.padding ? get('pad-control').offsetTop-8 : feedback.offsetTop-54;
    } catch (error) {
      if (!current()) return;
      feedback.textContent = runtimeAPI ? '实验未完成。' + error.message :
        '实验脚本暂时无法下载。选择已保留，点“运行对照”即可重试。';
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
    const projection = surface.abstract ? projectMathematics(tree) : projectExecution(tree, expanded, selected,view.peer);
    const options = { experiment: result, uid, interactive: false, closures: fields.enabled, selected, timing };
    const micro=surface.level==='source';
    const svg = surface.level==='stack' ? stackMap(tree,options).svg :
      micro ? drawMicro(tree,surface.source,{...options,small:compact,selected:surface.instruction.id}):
      surface.level === 'continuity' ? continuityWindow(tree,options).svg : drawFigure(tree, projection, options);
    const url = URL.createObjectURL(new Blob([surface.annotate(svg)], { type: 'image/svg+xml;charset=utf-8' }));
    const a = document.createElement('a');
    a.href = url;
    a.download = `${model}-step-${tree.step + 1}-block-${tree.layer}${micro?'-source-'+surface.source.site.key+'-'+surface.source.variant:surface.abstract ? '-' + surface.level : ''}${result&&!micro ? '-' + result.edit.id : ''}.svg`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
  function updateDock(pair,trial='',focus='') {
    const dock=get('dock');
    if (!dock) return;
    dock.outerHTML=renderDock(tree,view.nodes.get(selected),pair,trial);
    if (focus) get(focus)?.focus({preventScroll:true});
  }
  function chooseLine(id,focus=false,align=true) {
    const target=surface.source?.nodes.get(id);
    if (!target) return;
    nextLine=target.id;
    const op=target.results?.includes(selected)?selected:target.results?.[0]||target.op;
    if (op===selected && surface.level==='source') {
      const n=view.nodes.get(selected);
      surface.mark(n,focus,align,nextLine,null,()=>{
        nextLine=null;
        showTime(n,true);
        updateAddress(n,mathAt(math,n).family);
        folio.fromGraph(tree.records.get(n.id),focus);
      });
      panel.scrollTop=0;
      return;
    }
    if (op!==selected && tree.records.has(op)) {
      locate(op);
      if (!view.nodes.has(selected)) { render({focus,align}); return; }
    }
    highlight(focus,align);
  }
  function nextInstruction(forward) {
    const micro=surface.source;
    const here=surface.instruction;
    const list=[...micro.nodes.values()];
    const next=list[list.indexOf(here)+(forward?1:-1)];
    if (next && (forward||!next.origin)) return {local:next.id,label:microStamp(next)};
    const edge=micro.site.ids.at(forward?-1:0);
    const point=adjacent(tree.records.get(edge),forward);
    return point && {point,label:tree.records.get(point.id).label};
  }
  function tracePair([a,b],sender=false) {
    const visible=id=>view.nodes.has(id) && !view.nodes.get(id).run;
    if (!visible(a) || !visible(b) || selected!==b) {
      locate(a);
      locate(b);
      if (visible(a) && visible(b) && !view.pivot) highlight(false,true);
      else render({peer:a});
    }
    const fits=surface.showTransfer(a,b,sender);
    updateDock([a,b]);
    const target=get('light-wire');
    if (!target) return;
    if (!fits) {
      target.dataset.sourceNext=String(!sender);
      target.textContent=sender?'看接收':'看来源';
    }
    panel.scrollTop=get('dock').offsetTop-10;
    target.focus({preventScroll:true});
  }
  on(host,'change',event=>{
    if (event.target.hasAttribute('data-local-index')) {
      chooseLine(event.target.value);
      get('local-index')?.focus({preventScroll:true});
    }
    if (event.target.hasAttribute('data-slot')) updateDock(event.target.value.split('/'),'','slot');
    if (event.target.hasAttribute('data-trial')) updateDock(get('dock').dataset.dock.split('/'),event.target.value,'trial');
  });
  on(host, 'click', e => {
    if (e.target.closest('[data-sprout-step]') && surface.openBranch(e)) return;
    const pin=e.target.closest('[data-plug]');
    if (pin) {
      if (surface.level==='source') { chooseLine(pin.dataset.socket); return; }
      const graph=surface.abstract ? math : view;
      const wire=graph.links.find(l=>l.from+'/'+l.to===pin.dataset.plug);
      if (wire) tracePair(wire.reads[0]);
      return;
    }
    const instruction=e.target.closest('[data-instruction]');
    if (instruction) { chooseLine(instruction.dataset.instruction,true,false); return; }
    const op = e.target.closest('[data-op]');
    if (op) { activate(op.dataset.op,e); return; }
    const mathElement = e.target.closest('[data-math-node]');
    if (mathElement) { activateMath(mathElement.dataset.mathNode,e); return; }
    const journey = e.target.closest('[data-journey]');
    if (journey) { activateJourney(journey.dataset.journey); return; }
    const bookmark = e.target.closest('[data-stack-node]');
    if (bookmark) { activateStack(bookmark.dataset.stackNode,e); return; }
    const b = e.target.closest('button');
    if (!b) return;
    const d = b.dataset;
    if ('inside' in d) {
      surface.setZoom(surface.level==='source'?1:1.54,null,true,true);
      return;
    }
    if (d.localStep) { chooseLine(d.localStep,true); return; }
    if (d.cacheHop) {
      const hop=historyHops(surface.source,surface.instruction)[Number(d.cacheHop)];
      const destination=historyStep(instructions(tree,selected,hop.variant),hop);
      nextLine=destination.id;
      nextVariant=hop.variant;
      highlight(true,true);
      return;
    }
    if (d.variant) {
      nextVariant=d.variant;
      if (surface.source.site.key==='qkv' && (d.variant==='fused')!==tree.fused) {
        tree=executionTree(model,tree.step,tree.layer,{fused:d.variant==='fused'});
        if(timing?.example) timing=projectionSample(tree,timing.clock);
        render();
      } else if(timing?.site===surface.source.site.key && d.variant!==timing.variant) {
        timing=null;
        render();
      } else highlight(false,true);
      get('micro-panel').querySelector('[aria-pressed=true]')?.focus({preventScroll:true});
      return;
    }
    if (d.outTo) {
      showOperation(d.outTo);
      surface.setZoom(1,null,true,true);
      return;
    }
    if (d.lightWire) { tracePair(d.lightWire.split('/'),d.sourceNext==='true'); return; }
    if (d.goto) showOperation(d.goto, true);
    if (d.measure) {
      showOperation(d.measure);
      panel.scrollTop = get('feedback').offsetTop - 12;
      get('readout').querySelector('[data-measure="' + d.measure + '"]').focus({preventScroll:true});
    }
    if (d.port) showOperation(d.port);
    if ('valueAt' in d) jumpTo(tree.clock.at(Number(d.valueAt)));
    if ('lifetime' in d) jumpTo(fields.selected.points[Number(d.lifetime)]);
    if ('closeField' in d) fields.select('');
    if (d.only) fields.isolate();
    if ('swapFields' in d) fields.swap();
    if (d.fromOp && d.toOp) {
      const remote = 'sender' in d;
      if (!remote) {
        locate(d.fromOp);
        locate(d.toOp);
        render({peer:d.fromOp});
      }
      const fits = surface.showTransfer(d.fromOp,d.toOp,d.sender==='true');
      updateDock([d.fromOp,d.toOp]);
      const link = get('boundaries').querySelector(`[data-from-op="${d.fromOp}"][data-to-op="${d.toOp}"]`);
      link.setAttribute('aria-pressed','true');
      if (!fits) {
        link.dataset.sender = String(d.sender!=='true');
        link.textContent = (link.dataset.sender==='true'?'看来源 · ':'看接收 · ') +
          tree.records.get(d.fromOp).label+' → '+tree.records.get(d.toOp).label;
      }
      link.focus({preventScroll:true});
    }
    if (d.domainRun) {
      edit.value = d.domainRun;
      experiment();
    }
    if ('prevOp' in d || 'nextOp' in d) walk('nextOp' in d);
    if ('handoff' in d) jumpTo(handoffs(tree, selected)[Number(d.handoff)]);
    if (d.occurrence) showOperation(math.nodes.get(d.occurrence).focus);
    if (d.essay) readEssay(b);
    if (d.readProof) folio.open({id:'atlas-'+d.readProof});
    if ('openVolume' in d) {
      const card=get('operation-reading');
      const id=card?.dataset.reading;
      const page=Number(card?.dataset.page||0);
      folio.resume({id,matchPoint:true,range:readings.current?.books[id]?.pages[page]?.lines});
    }
    if (d.follow) startGuide(d.follow);
    if ('guideAt' in d) visit(Number(d.guideAt));
    if ('guidePrev' in d) visit(guide.index - 1);
    if ('guideNext' in d) visit(Number(d.index));
    if ('stopGuide' in d) {
      guide = null;
      get('guide').hidden = true;
      get('guide').replaceChildren();
      panel.scrollTop = 0;
    }
    if (d.related) enterStructure(d.related);
    if (d.counterpart) switchModel({ model: wan ? 'h3' : 'wan', math: d.counterpart },
      { model, step: tree.step, layer: tree.layer, math: d.counterpart, op: selected });
    if ('drill' in d) { showOperation(get('member').value, true); surface.setZoom(1); }
    if ('wheelMode' in d) {
      const zoom=drawing.dataset.wheelZoom!=='true';
      drawing.dataset.wheelZoom=String(zoom);
      b.setAttribute('aria-pressed',String(zoom));
      b.textContent=zoom?'滚轮缩放':'滚轮滚动';
      b.title=zoom?'滚轮缩放，拖动平移。点此切到滚动浏览':'滚轮浏览，Ctrl + 滚轮缩放。点此切到滚轮缩放';
    }
    if ('semantic' in d) surface.setZoom(surface.level === 'math' ? 1 : .62,null,true,true);
    if ('overview' in d) surface.setZoom(.2,null,true,true);
    if ('opLevel' in d) surface.setZoom(1,null,true,true);
    if ('continuity' in d) surface.setZoom(.38,null,true,true);
    if (d.expand) activate(d.expand);
    if (d.fold) surface.reflow(d.fold,()=>{
      expanded.delete(d.fold); selected=d.fold; render({focus:true});
    },false);
    if ('collapse' in d) { expanded.clear(); selected = 'encode'; render(); surface.setZoom(1, null, false); drawing.scrollTop = 0; }
    if ('svg' in d) download();
    if ('readJump' in d) {
      const note = get('operation-reading');
      panel.scrollTop = note.offsetTop - 12;
      note.focus({ preventScroll: true });
    }
    if ('lab' in d || 'labJump' in d) {
      if (folio.active) folio.close(true);
      panel.scrollTop = edit.closest('section').offsetTop;
      edit.focus({ preventScroll: true });
    }
    if ('more' in d || 'less' in d || 'fit' in d) {
      surface.setZoom('fit' in d ? 1 : surface.zoom + ('more' in d ? .2 : -.2));
    }
    if ('run' in d) experiment();
    if ('clear' in d) { resetResult(); render(); get('run').focus({ preventScroll: true }); }
  });
  function walk(forward) {
    if (surface.level==='source') {
      const next=nextInstruction(forward);
      if (!next) return;
      if (next.local) chooseLine(next.local);
      else {
        nextLine=forward?'first':'last';
        jumpTo(next.point);
      }
      return;
    }
    const n = tree.records.get(selected);
    const point = adjacent(n, forward);
    if (!point) return;
    jumpTo(point);
    if (surface.abstract) surface.setZoom(1);
  }
  on(get('clock'), 'input', event => {
    const point = tree.clock.at(Number(event.target.value) - 1);
    const label = tree.records.get(point.id).label;
    const stamp = point.zone === 'request' ? '请求' : point.zone === 'decode' ? '解码'
      : '预测 ' + (point.step + 1) + (point.zone === 'block' ? ' · 层 ' + (point.layer + 1) : '');
    get('stamp').textContent = 'τ ' + (tree.clock.tickAt(point.index)+1) + '  ·  ' + stamp + ' · ' + label;
    get('count').textContent = (point.index + 1) + ' / ' + tree.clock.total;
  });
  on(get('clock'), 'change', event => {
    jumpTo(tree.clock.at(Number(event.target.value) - 1));
    if (surface.abstract) surface.setZoom(1);
  });
  on(structure, 'change', e => {
    if (e.target.matches('[data-member]')) showOperation(e.target.value);
  });
  on(get('boundaries'), 'change', e => {
    if (e.target.matches('[data-module-scope]')) jumpTo(fields.modulePoint(e.target.value));
    if (e.target.matches('[data-compare-scope]')) {
      fields.compareWith(e.target.value);
      if (surface.level === 'continuity') surface.setZoom(.62);
      get('compare-scope')?.focus({preventScroll:true});
    }
    if (e.target.matches('[data-layer-scope]')) {
      const key = e.target.value;
      jumpTo(fields.layerPoint(key));
      surface.setZoom(key === 'main' ? .38 : 1);
    }
  });
  on(drawing, 'keydown', e => {
    if (e.defaultPrevented || e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
      e.preventDefault();
      walk(e.key === 'ArrowRight');
      drawing.focus({ preventScroll: true });
    }
    if (['+', '=', '-', '0'].includes(e.key)) {
      e.preventDefault();
      surface.setZoom(e.key === '0' ? 1 : surface.zoom + (e.key === '-' ? -.2 : .2));
    }
    if ((e.target.dataset.op || e.target.dataset.mathNode || e.target.dataset.journey || e.target.dataset.stackNode || e.target.dataset.instruction) && (e.key === 'Enter' || e.key === ' ')) {
      e.preventDefault();
      if (e.target.dataset.op) activate(e.target.dataset.op);
      else if (e.target.dataset.instruction) chooseLine(e.target.dataset.instruction,true,false);
      else if (e.target.dataset.journey) activateJourney(e.target.dataset.journey);
      else if (e.target.dataset.stackNode) activateStack(e.target.dataset.stackNode);
      else activateMath(e.target.dataset.mathNode);
    }
  });
  for (const key of ['step', 'layer']) on(get(key), 'change', e => move(key, Number(e.target.value)));
  on(get('math-index'), 'change', e => enterStructure(e.target.value));
  on(edit, 'change', () => {
    const choice = edit.value;
    resetResult();
    render({ align: false });
    edit.value = choice;
    updatePadding();
    panel.scrollTop = edit.closest('section').offsetTop;
  });
  on(get('pad-count'),'change',()=>{
    if (wan && edit.value==='padding') experiment();
  });
  on(get('locate'), 'change', e => {
    if (!e.target.value) return;
    const id = e.target.value;
    if (tree.records.get(id).group) expand(id);
    else locate(id);
    e.target.value = '';
    render();
    if (surface.abstract) surface.setZoom(1);
  });
  const playback=createPlayback(host,surface,chooseLine,abort.signal);
  on(get('inside'),'pointerenter',e=>{ if (e.pointerType==='mouse') surface.previewSource(); });
  on(get('inside'),'focus',e=>{ if (e.target.matches(':focus-visible')) surface.previewSource(); });
  // Switching figure metrics rebuilds the projections. Rebase the
  // viewport immediately, but keep the moving pair alive until it rests.
  let refitFrame;
  function refit() {
    refitFrame=null;
    if(surface.moving) {
      refitFrame=requestAnimationFrame(refit);
      return;
    }
    if(!drawing.clientWidth || compact===(drawing.clientWidth<620)) return;
    const saved=surface.captureView();
    if(surface.level==='source') { nextLine=surface.instruction.id; nextVariant=surface.source.variant; }
    render();
    surface.resize(saved);
  }
  const observer = new ResizeObserver(() => {
    const width=drawing.clientWidth;
    if(!width) return;
    const crossing=compact!==(width<620);
    if(!crossing || surface.moving) surface.resize();
    if(crossing && refitFrame==null) refit();
  });
  if (opening) {
    const op = tree.records.get(context.op);
    const chosen = op && mathAt(projectMathematics(tree), op)?.family === opening.id;
    locate(chosen ? op.id : opening[model]);
  } else if (context?.readOp && tree.records.has(context.readOp)) {
    locate(context.readOp);
  } else {
    expand(group);
    if (context?.id.includes('ROPE')) locate('qrope');
  }
  if (context?.level==='source') {
    const n=tree.records.get(selected);
    if (n.group||n.jump) {
      const point=tree.clock.at(n.first);
      tree=executionTree(model,point.step,point.layer,tree);
      get('step').value=point.step;
      get('layer').value=point.layer;
      locate(point.id);
    }
  }
  render();
  get('flow-exit').focus({ preventScroll: true });
  observer.observe(drawing);
  if (context?.book) folio.open({id:context.book,line:context.at||1,fragment:context.fragment,
    restore:!!opening && context.op===selected});
  return { destroy() { abort.abort(); observer.disconnect(); cancelAnimationFrame(refitFrame); } };
}
