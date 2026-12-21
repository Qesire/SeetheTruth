// All geometry is in SVG units. The browser scales a single viewBox. Labels
// never reflow on zoom. This same drawing is serialized for publication.
import { actionBreak, actionText } from './atlas-actions.js';
import { mathById } from './atlas-math.js';
import { mathAt } from './atlas-projection.js';
import { timeSpans } from './atlas-time.js';
import { contourSVG } from './atlas-contours.js';
import { valueLife } from './atlas-values.js';
import { sourceScope } from './atlas-sources.js';
import { lifeBand } from './atlas-lifespan.js';
import { drawObservation } from './atlas-observation.js';
import { route, drawFinger } from './atlas-routing.js';
import { drawWire, wireMarkers } from './atlas-wires.js';
import { projectTiming, timeMeta, timeText } from './atlas-durations.js';
import { printScale } from './atlas-time-scale.js';
import { outputPort } from './atlas-tensors.js';
import { profile, profiles, outline, lane } from './atlas-shapes.js';

export const escape = value => String(value).replace(/[&<>"']/g, char =>
  ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&apos;' })[char]);
export const format = x => x === 0 ? '0' : Math.abs(x) < .0001 ? x.toExponential(2) : Number(x.toFixed(5)).toString();

export function reading(tree, experiment, item) {
  if (!experiment) return null;
  if (item.math) item = tree.records.get(item.focus);
  return experiment.probes.get(tree.model === 'wan' && !experiment.padding ? item.probe : item.id);
}

export function shortTitle(label) {
  return label.replace('每个时间平面上的单头空间注意力', '空间注意力').replace('文字 token 进入 4096 维', '查词嵌入')
    .replace('产生均值与方差参数的特征', '后验参数').replace(/^(编码|解码)尺度 (\d)，残差块 /, '尺度 $2 · 残差 ')
    .replace('文本编码末端归一化', '文本归一化').replace(/^(编码|解码)中间/, '中间').replace('文本编码第 ', '文本层 ').replace(/(文本层 \d+) 层/, '$1')
    .replace(/stage (\d) · ResNet /, '级 $1 · 残差 ').replace(/stage (\d) · /, '级 $1 · ');
}

const gutter = 92;
const axisX = 66;
const tickInk = '#465d68';

// Keep one narrow channel between adjacent bands. Only a staggered sibling
// or a measured completion can widen the band. Hidden time lives on the
// broken ruler, not in an expanse of blank paper.
function diagramLayout(view, small, hasResult, legendHeight, timing) {
  const clock=view.intervals=projectTiming(timing,view);
  const math = view.kind === 'math';
  const maxCols = Math.max(...view.rows.map(row => row.length));
  const paper = math ? (small ? (maxCols > 2 ? 676 : 514) : 714) : small ? (maxCols > 3 ? 752 : 614) : 804;
  const width = paper + gutter;
  const height = (small ? 96 : 84) + (hasResult ? 18 : 0);
  const unit = height + 24;
  const sections = [], breaks = [], ticks = [];
  let y = (hasResult ? 151 : 109) + legendHeight;
  let prev, tail=0;
  for (const row of view.rows) {
    const { section, tick } = row[0];
    const measured=row.every(n=>clock.has(n.id));
    const shifts=row.map(n=>measured?(clock.get(n.id).end/timing.total-.5)*unit/4:n.offset*unit);
    const head=Math.min(...shifts);
    if (prev != null) {
      const delta = tick - prev;
      if (delta < 1) throw Error('时间轴逆行');
      if (delta > 1) breaks.push({ from:prev, to:tick, y:y + height + tail + 12 });
      y += unit+tail-head;
    }
    if (sections.at(-1)?.label !== section) sections.push({ label:section, y:y+head-8 });
    const slots=[...new Set(row.map(n=>n.offset))].sort((a,b)=>a-b);
    // Keep the logical tick, contact clearance and order of unobserved
    // operations. The observed completion fits inside a quarter-tick band.
    const positions={};
    ticks.push({ at:tick, y:y + height/2, slots, ...(measured?{positions}:{}) });
    // Align the two sides of a residual join with Q and V. Through the
    // narrower centre column this leaves a continuous channel on either
    // side of K for long-lived state and modulation, including at splits.
    const pitch = math ? (small && maxCols > 2 ? 186 : 204) : small ? 174 : 230;
    const fork = !math && row.length===2 && row.some(n=>n.id==='residual'||n.id==='up');
    row.forEach((n,i) => {
      const branch = math ? null : fork ? i*2-1 : lane(n.id);
      n.x = gutter + paper/2 + pitch*(branch ?? i-(row.length-1)/2);
      const dy=shifts[i];
      if (measured) positions[n.offset]=dy;
      n.y = y + dy;
      const compact = !math && n.zone==='block';
      n.width = compact ? (branch===null && row.length===1 ? (small?156:206) : (small?132:174)) :
        (math ? 176 : small ? (row.length===3 || branch!==null ? 144 : 154) : 200) +
        (row.length === 1 && branch===null ? (small && !math ? 28 : 60) : 0);
      n.height = height;
    });
    row.sort((a,b)=>a.x-b.x);
    tail=Math.max(...shifts);
    prev = tick;
  }
  const scale = { unit, ticks, breaks };
  view.scale = scale;
  return { sections, width, height:Math.ceil(y+height+tail+24), scale };
}

function ruler(scale, text) {
  const { ticks, breaks } = scale;
  const ink = '#8c9da3', x = axisX;
  let y = ticks[0].y-22;
  const parts = [text(x-6,y-9,'τ ↓',15,tickInk,true,'end')];
  const stem = end => parts.push(`<path d="M${x} ${y}V${end}" fill="none" stroke="${ink}" stroke-width="1.4"/>`);
  for (const gap of breaks) {
    const mid = gap.y;
    const delta = gap.to-gap.from;
    stem(mid-9);
    parts.push(`<path data-time-break="${delta}" d="M${x-6} ${mid}l12-10m-12 20 12-10" stroke="${tickInk}" stroke-width="2.3" fill="none"><title>折叠间隔 · 相邻结果相距 ${delta} 个逻辑时刻</title></path>`);
    parts.push(text(x-11,mid+4,'+'+delta,12.5,tickInk,true,'end'));
    y = mid+9;
  }
  stem(ticks.at(-1).y + 21);
  for (const { at, y, minor, slots, positions } of ticks) {
    parts.push(`<path data-tick-mark="${at}" d="M${x-4} ${y}h${minor?7:12}" stroke="${ink}" stroke-width="${minor?1:1.7}"/>`);
    if (!minor) parts.push(text(x-8,y+5,String(at+1),14,tickInk,false,'end'));
    for (const offset of slots||[]) if (offset||positions)
      parts.push(`<path data-subtick="${offset}" d="M${x} ${y+(positions?.[offset]??offset*scale.unit)}h7" stroke="${positions?'#994413':'#445f68'}" stroke-width="1.5"/>`);
  }
  return parts.join('');
}


export function drawFigure(tree, view, { experiment, small = false, uid = 'flow', interactive = true, mathView, closures = [], selected, timing } = {}) {
  const math = view.kind === 'math';
  const columns = small ? 2 : 3;
  const legendHeight = interactive || !closures.length ? 0 : 25 * Math.ceil(closures.length / columns) + 26;
  const measurementHeight = !interactive && experiment?.shape ? 190 : 0;
  const { width, height, sections, scale } = diagramLayout(view, small, !!experiment, legendHeight + measurementHeight, timing);
  const measured=view.intervals.size>0, inset=!interactive&&measured?144:0;
  const { wires, contacts } = route(tree, view, width, gutter);
  const wan = tree.model === 'wan';
  const ink = wan ? '#195c66' : '#674887';
  const tint = wan ? '#e2efeb' : '#eee8f4';
  const gold = '#a44812';
  const title = `${tree.spec.title}   /   预测 ${tree.step + 1} / ${tree.spec.calls}   ·   第 ${tree.layer + 1} 层`;
  const text = (x, y, s, size, color, strong = false, align = 'middle') =>
    `<text x="${x}" y="${y}" font-size="${size}" fill="${color}" text-anchor="${align}" font-weight="${strong ? 650 : 400}">${escape(s)}</text>`;
  const parts = [
    `<svg xmlns="http://www.w3.org/2000/svg" data-figure="${math ? 'math' : 'ops'}" data-tick-unit="${scale.unit}" role="group" aria-label="${escape(title)}" viewBox="${-inset} 0 ${width+inset} ${height}" width="${width+inset}" height="${height}" font-family="system-ui, 'Microsoft YaHei', sans-serif">`,
    `<title>${escape(title)}</title><desc>从上到下按逻辑时刻 τ 排列。${measured?'实测小尺等时，整行有记录时组内位置按完成时刻偏移。':'独立分支按源码求值次序上下错开，协同输出同高。刻度与实际耗时无关。'}双斜线标出折叠间隔。箭头表示读取。虚线气泡表示调用内的数学分解。</desc>`,
    interactive ? '' : `<rect x="${-inset}" width="100%" height="100%" fill="#faf9f3"/>`,
    '<defs>' + wireMarkers(uid) + '</defs>',
    text(width / 2, 31, title, small ? 17 : 20, ink, true),
    text(width / 2, 56, (measured?timing.label+' · 小尺等时':math ? '同符号同结构' : tree.spec.schedule) + '   ·   ↓ 求值次序   ·   // 折叠间隔', 14, '#495859'),
  ];
  if (!interactive) {
    const metadata = {
      model: tree.model, step: tree.step, layer: tree.layer, time: tree.time, expert: tree.expert, selected, fusedQKV: tree.fused,
      projection: math ? 'math' : 'operations', logicalLength: tree.clock.total, reference:sourceScope(tree),
      timeline: { tickCount:tree.clock.tickCount, ...scale }, timing:timeMeta(timing,view.intervals), profiles,
      closures: closures.map(c => ({ ...c, members: [...c.members] })),
      articles: math ? Object.fromEntries(Array.from(mathById, ([k, s]) => [k, s.slug])) : undefined,
      experiment: experiment && { id: experiment.edit.id, scope: experiment.scope, evidence: experiment.current.evidence, shape: experiment.shape },
      operations: Array.from(view.nodes.values(), n => ({
        id: n.id, label: n.label, value: n.value, action:actionText(tree.model,n), detail: n.detail, source: n.source, path: n.path,
        inputs: n.inputs, lecture: n.lecture.href, probe: reading(tree, experiment, n) || undefined,
        family: n.family, focus: n.focus, members: n.members, run:n.run, first: n.first, last: n.last,
        spans: timeSpans(tree, n.members), startTick:n.startTick, tick:n.tick, offset:n.offset, centreY:n.y+n.height/2,
        profile:math ? 'math' : profile(n),
      })),
      // Internal edges disappear from a collapsed drawing. Retain their
      // witnesses so the exported graph can still be audited or expanded.
      leaves: tree.leaves.map(n => ({
        id: n.id, title: n.label, reads: n.reads, first: n.first, last: n.last, lecture: n.lecture.href,
        lifetime: n.jump ? undefined : valueLife(tree,n), output:outputPort(tree,n.id),
      })),
      links: wires.map(({from,to,reads,send})=>({from,to,reads,port:send.spec})),
    };
    parts.push('<metadata>' + escape(JSON.stringify(metadata)) + '</metadata>');
    if(measured) {
      const id=math && tree.records.has(selected)?mathAt(view,tree.records.get(selected))?.id:selected;
      const anchor=view.nodes.get(view.intervals.has(id)?id:view.intervals.keys().next().value);
      parts.push(printScale(timing,view.intervals.get(id),Math.max(28,Math.min(height-420,anchor.y-110))));
    }
  }
  if (experiment) {
    parts.push(text(width / 2, 80, experiment.scope, 14, gold, true));
    const metric=experiment.padding?'图中标出干预后第 1 行的结果':wan?'Δ 为最大绝对差':'音频份额与读取值为干预后结果';
    parts.push(text(width / 2, 101, experiment.edit.label + '   ·   '+metric, small && math ? 12 : 14, gold));
    if (measurementHeight) {
      parts.push(drawObservation(experiment.shape, '', (width-290)/2));
      parts.push(text(width/2,291,wan?'每行六维的最大绝对差 · 色阶按下方界值分档':'单查询的权重份额 · 三个坐标之和为 1',13,'#465959'));
    }
  }
  if (interactive) parts.push('<g data-fields="" pointer-events="none" aria-hidden="true"></g>');
  else if (closures.length) {
    const baseY = experiment ? 128 + measurementHeight : 81;
    for (const [i, c] of closures.entries()) {
      const x = 38 + (width - 48) / columns * (i % columns);
      const y = baseY + 25 * Math.floor(i / columns);
      parts.push(`<rect x="${x}" y="${y-12}" width="24" height="13" rx="5" fill="${c.tint}" stroke="${c.color}" stroke-width="2" ${c.dash ? `stroke-dasharray="${c.dash}"` : ''}/>`);
      parts.push(text(x+31, y, c.title, 14, c.color, true, 'start'));
      parts.push(contourSVG(view, c));
    }
    parts.push(text(width/2, baseY + legendHeight - 28, '轮廓表示归属，小圆点表示部分覆盖。箭头仍表示实际读取。', 13, '#526264'));
  }
  parts.push('<g data-clock-axis="">'+ruler(scale,text)+'</g>');
  if (!interactive && selected) parts.push(lifeBand(tree,view,tree.records.get(selected)));
  for (const link of wires) {
    const hint = link.reads.map(([a, b]) => tree.records.get(a).label + ' → ' + tree.records.get(b).label).join(' / ');
    parts.push(drawWire(link, view.nodes, uid, interactive, escape(hint+' · '+link.send.spec.label),
      !interactive && (link.from===selected || link.to===selected)));
  }
  for (const sec of sections) {
    parts.push(text(gutter+12, sec.y, sec.label, 12.5, ink, true, 'start').replace('<text ', '<text pointer-events="none" paint-order="stroke" stroke="#faf9f3" stroke-width="3" '));
  }
  for (const row of view.rows) for (const n of row) {
    const { x, y, width: w, height: h } = n;
    const interval=view.intervals.get(n.id);
    const action=actionText(tree.model,n);
    const sentence=(color)=>{
      const size=small?13:13.5;
      const wrap=small && action.length*size>w-19;
      const mid=wrap?actionBreak(action):0;
      const lines=wrap?[action.slice(0,mid),action.slice(mid)]:[action];
      return lines.map((s,i)=>text(0,wrap?41+16*i:small?49:46,s,size,color)
        .replace('<text ','<text data-action="" ')).join('');
    };
    const elapsed=interval?' · 实测 '+timeText(interval.duration):'';
    const result = reading(tree, experiment, n);
    const changed = result && (result.metric || result.max > 1e-12);
    const family = mathById.get(math ? n.family : mathView && mathAt(mathView, n)?.family);
    if (math) {
      const detail = n.members.map(id => tree.records.get(id).label).join('、');
      const caption = family.name + ' · ' + n.label + '，' + action + n.value + elapsed;
      const attrs = interactive ? `tabindex="0" role="button" aria-label="${escape(caption)}" aria-pressed="false"` : '';
      const line = 0;
      parts.push(`<g data-math-node="${n.id}" data-tick="${n.tick}" data-offset="${n.offset}" data-family="${n.family}" color="${family.color}" transform="translate(${x} ${y})" ${attrs}><title>${escape(caption + '。' + detail)}</title>`);
      parts.push(`<rect x="${-w / 2}" width="${w}" height="${h}" rx="24" fill="${family.tint}" stroke="${changed ? gold : family.color}" stroke-opacity="${changed ? 1 : .62}" stroke-width="${changed ? 2.6 : 1.55}"/>`);
      parts.push(`<path d="${family.icon}" transform="translate(${-w / 2 + 10} ${line + 9}) scale(.84)" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>`);
      parts.push(text(12, line + 25, n.label, 18, family.color, true));
      parts.push(sentence('#314744'));
      parts.push(text(0, small?77:67, n.value, small?13.5:15, '#435855'));
      if (result) {
        const value = result.metric ? result.metric + ' ' + format(result.b) : 'Δ ' + format(result.max);
        parts.push(text(0, h-16, value, 14, changed ? gold : '#475e5e', true).replace('<text ','<text data-observation="" '));
      }
      parts.push('</g>');
      continue;
    }
    const bg = n.group ? tint : '#fffefa';
    const kind=profile(n);
    const caption = n.label + '，' + action + n.value + '，'+profiles[kind] + (n.run ? '，选择执行位置' : n.group ? '，展开' : n.jump ? '，定位' : '') + elapsed;
    const mark = n.run ? '⌄' : n.group ? '+' : n.jump ? '↳' : '';
    const line = small?-4:-5;
    const label = shortTitle(n.label);
    const attrs = interactive ? `tabindex="0" role="button" aria-label="${escape(caption)}" aria-pressed="false"` : '';
    parts.push(`<g data-op="${n.id}" data-tick="${n.tick}" data-offset="${n.offset}" data-profile="${kind}" transform="translate(${x} ${y})" ${attrs}><title>${escape(caption + '。' + n.detail)}</title>`);
    if (n.run) {
      parts.push(`<path data-run-count="${n.children.length}" d="M${-w/2+22} 6v-9h${w-44}v9 M${-w/2+32} -3v-3h${w-64}v3" fill="none" stroke="${ink}" stroke-width="1.4"/>`);
    }
    if (interactive && family && !n.group) {
      parts.push(`<path data-halo="${family.id}" d="${outline(kind,w+8,h+8)}" transform="translate(0 -4)" fill="${family.tint}" stroke="${family.color}" stroke-opacity=".48" stroke-width="1.6"/>`);
    }
    parts.push(`<path data-body="" d="${outline(kind,w,h)}" fill="${bg}" stroke="${changed ? gold : n.group ? ink : '#70878b'}" stroke-width="${changed ? 2.5 : n.group ? 1.7 : 1.3}" ${kind==='inside'?'stroke-dasharray="5 3"':''}/>`);
    parts.push(text(mark ? -7 : 0, line + 28, label, small ? 16 : 18, ink, true));
    if (mark) parts.push(text(w / 2 - 17, line + 29, mark, 19, ink, true));
    parts.push(sentence('#324645'));
    parts.push(text(0, small?77:66, n.value, small ? 13.5 : 14.5, '#526362'));
    if (result) {
      const value = result.metric ? result.metric + ' ' + format(result.b) : 'Δ ' + format(result.max);
      parts.push(text(0, h-16, value, 14, changed ? gold : '#475e5e', true).replace('<text ','<text data-observation="" '));
    }
    parts.push('</g>');
  }
  for (const p of contacts) {
    const legend=p.size.unit ? ' · 每齿 '+p.size.unit+' 维' : ' · 示意符号';
    const desc=p.links.map(l=>view.nodes.get(p.output?l.to:l.from).label).join('、');
    parts.push(drawFinger(p,escape((p.output?'送至':'读取自')+desc+' · '+p.spec.label+legend),interactive));
  }
  return parts.join('') + '</svg>';
}
