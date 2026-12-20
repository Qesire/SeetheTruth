// All geometry is in SVG units. The browser scales a single viewBox. Labels
// never reflow on zoom. This same drawing is serialized for publication.
export const escape = value => String(value).replace(/[&<>"']/g, char =>
  ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&apos;' })[char]);
export const format = x => x === 0 ? '0' : Math.abs(x) < .0001 ? x.toExponential(2) : Number(x.toFixed(5)).toString();

export function reading(tree, experiment, item) {
  if (!experiment) return null;
  return experiment.probes.get(tree.model === 'wan' ? item.probe : item.id);
}

function shortTitle(label) {
  return label.replace('每个时间平面上的单头空间注意力', '空间注意力').replace('文字 token 进入 4096 维', '查词嵌入')
    .replace('产生均值与方差参数的特征', '后验参数').replace(/^(编码|解码)尺度 (\d)，残差块 /, '尺度 $2 · 残差 ')
    .replace('文本编码末端归一化', '文本归一化').replace(/^(编码|解码)中间/, '中间').replace('文本编码第 ', '文本层 ').replace(/(文本层 \d+) 层/, '$1')
    .replace(/stage (\d) · ResNet /, '级 $1 · 残差 ').replace(/stage (\d) · /, '级 $1 · ');
}

function diagramLayout(view, small, hasResult) {
  const width = small ? 528 : 768;
  const height = hasResult ? 86 : 68;
  const gap = 40;
  const sections = [];
  let y = hasResult ? 126 : 78;
  view.rows.forEach(row => {
    const { section } = row[0];
    if (sections.at(-1)?.label !== section) {
      sections.push({ label: section, y: y + 8 });
      y += 29;
    }
    const pitch = small ? 154 : 219;
    row.forEach((n, i) => {
      n.x = width / 2 + pitch * (i - (row.length - 1) / 2);
      n.y = y;
      n.width = (small ? 144 : 200) + (row.length === 1 ? 60 : 0);
      n.height = height;
    });
    y += height + gap;
  });
  return { sections, width, height: y - 10 };
}

// Long reads (residual skips, V and request conditions) travel along free
// side lanes. Only the gaps between rows carry horizontal segments.
function route(view, width) {
  const rails = [[], []];
  const bus = new Map();
  const wires = [];
  // Every consumer of the same distant output branches off one continuous
  // line. Allocate by lifetime so unfolding 50 layers does not add 50 lanes.
  for (const row of view.rows) for (const n of row) {
    const targets = n.outputs.map(id => view.nodes.get(id)).filter(t => t.rank > n.rank + 1);
    if (!targets.length) continue;
    const free = rails.map(set => {
      const slot = set.findIndex(end => end <= n.rank);
      return slot < 0 ? set.length : slot;
    });
    const side = n.x === width / 2 || Math.abs(free[0] - free[1]) >= 2 ? Number(free[1] < free[0]) : Number(n.x > width / 2);
    const lane = free[side];
    rails[side][lane] = Math.max(...targets.map(t => t.rank));
    const offset = 7 + lane * (width < 600 ? 4 : 6);
    const rail = side ? width - offset : offset;
    bus.set(n.id, { lane, side, rail });
  }
  const ports = new Map();
  for (const n of view.nodes.values()) {
    const neighbors = ids => ids.map(id => view.nodes.get(id));
    const byX = (a, b) => a.x - b.x;
    const direct = neighbors(n.outputs).filter(t => t.rank === n.rank + 1).sort(byX).map(t => t.id);
    if (bus.has(n.id)) bus.get(n.id).side ? direct.push('*') : direct.unshift('*');
    const inputs = neighbors(n.inputs).map(p => ({ id: p.id, x: p.rank + 1 === n.rank ? p.x : bus.get(p.id).rail }));
    ports.set(n.id, { inputs: inputs.sort(byX).map(p => p.id), outputs: direct });
  }
  const port = (n, ids, id) => n.x + (ids.indexOf(id) - (ids.length - 1) / 2) * Math.min(23, (n.width - 60) / ids.length);
  for (const link of view.links) {
    const a = view.nodes.get(link.from);
    const b = view.nodes.get(link.to);
    const x = port(a, ports.get(a.id).outputs, b.rank === a.rank + 1 ? b.id : '*');
    const u = port(b, ports.get(b.id).inputs, a.id);
    const y = a.y + a.height;
    const v = b.y - 2;
    let path;
    if (b.rank === a.rank + 1) {
      const mid = y + (v - y) * .53;
      path = `M${x} ${y} C${x} ${mid} ${u} ${mid} ${u} ${v}`;
    } else {
      const { side, rail, lane } = bus.get(a.id);
      const top = y + 10 + 3 * lane;
      const bottom = v - 11 - 3 * lane;
      const sign = side ? 1 : -1;
      path = `M${x} ${y} V${top - 5} q0 5 ${5 * sign} 5 H${rail - 5 * sign} q${5 * sign} 0 ${5 * sign} 5 V${bottom - 5} q0 5 ${-5 * sign} 5 H${u + 5 * sign} q${-5 * sign} 0 ${-5 * sign} 5 V${v}`;
    }
    wires.push({ ...link, path });
  }
  return wires;
}

export function drawFigure(tree, view, { experiment, small = false, uid = 'flow', interactive = true } = {}) {
  const { width, height, sections } = diagramLayout(view, small, !!experiment);
  const wan = tree.model === 'wan';
  const ink = wan ? '#195c66' : '#674887';
  const tint = wan ? '#e2efeb' : '#eee8f4';
  const gold = '#a44812';
  const palette = { muted: '#94a4a1', active: ink };
  const title = `${tree.spec.title}   /   预测 ${tree.step + 1} / ${tree.spec.calls}   ·   Block ${tree.layer}`;
  const text = (x, y, s, size, color, strong = false, align = 'middle') =>
    `<text x="${x}" y="${y}" font-size="${size}" fill="${color}" text-anchor="${align}" font-weight="${strong ? 650 : 400}">${escape(s)}</text>`;
  const parts = [
    `<svg xmlns="http://www.w3.org/2000/svg" role="group" aria-label="${escape(title)}" viewBox="0 0 ${width} ${height}" width="${width}" height="${height}" font-family="system-ui, 'Microsoft YaHei', sans-serif">`,
    `<title>${escape(title)}</title><desc>从上向下按依赖排列。箭头从生产者指向读取者。间距不表示耗时。带加号的节点包含子图。</desc>`,
    `<rect width="100%" height="100%" fill="#faf9f3"/>`,
    '<defs>' + Object.entries(palette).map(([kind, color]) =>
      `<marker id="${uid}-${kind}" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="8" markerHeight="8" markerUnits="userSpaceOnUse" orient="auto"><path d="M0,0 8,4 0,8Z" fill="${color}"/></marker>`).join('') + '</defs>',
    text(width / 2, 31, title, small ? 17 : 20, ink, true),
    text(width / 2, 56, tree.spec.schedule + '   ·   向下为计算顺序，箭头表示数据读取', 14, '#495859'),
  ];
  if (!interactive) {
    const metadata = {
      model: tree.model, step: tree.step, layer: tree.layer, time: tree.time, expert: tree.expert,
      experiment: experiment && { id: experiment.edit.id, scope: experiment.scope, evidence: experiment.current.evidence },
      operations: Array.from(view.nodes.values(), n => ({
        id: n.id, label: n.label, value: n.value, detail: n.detail, source: n.source, path: n.path,
        inputs: n.inputs, lecture: n.lecture.href, probe: reading(tree, experiment, n) || undefined,
      })),
      links: view.links,
    };
    parts.push('<metadata>' + escape(JSON.stringify(metadata)) + '</metadata>');
  }
  if (experiment) {
    parts.push(text(width / 2, 80, experiment.scope, 14, gold, true));
    parts.push(text(width / 2, 101, experiment.edit.label + (wan ? '   ·   Δ 为最大绝对差' : '   ·   音频份额与读取值为干预后结果'), 14, gold));
  }
  for (const sec of sections) {
    parts.push(text(49, sec.y, sec.label, 14, ink, true, 'start'));
  }
  for (const link of route(view, width)) {
    const hint = link.reads.map(([a, b]) => tree.records.get(a).label + ' → ' + tree.records.get(b).label).join(' / ');
    parts.push(`<path data-read="${link.from}/${link.to}" d="${link.path}" fill="none" stroke="${palette.muted}" stroke-width="1.45" opacity=".72" marker-end="url(#${uid}-muted)"><title>${escape(hint)}</title></path>`);
  }
  for (const row of view.rows) for (const n of row) {
    const { x, y, width: w, height: h } = n;
    const result = reading(tree, experiment, n);
    const changed = result && (result.metric || result.max > 1e-12);
    const bg = n.group ? tint : '#fffefa';
    const caption = n.label + '，' + n.value + (n.group ? '，展开' : n.jump ? '，定位' : '');
    const mark = n.group ? '+' : n.jump ? '↳' : '';
    const line = result ? 0 : (h - 68) / 2;
    const label = shortTitle(n.label);
    const attrs = interactive ? `tabindex="0" role="button" aria-label="${escape(caption)}" aria-pressed="false"` : '';
    parts.push(`<g data-op="${n.id}" transform="translate(${x} ${y})" ${attrs}><title>${escape(caption + '。' + n.detail)}</title>`);
    parts.push(`<rect x="${-w / 2}" width="${w}" height="${h}" rx="${n.group ? 19 : 32}" fill="${bg}" stroke="${changed ? gold : n.group ? ink : '#99aaa6'}" stroke-width="${changed ? 2.5 : n.group ? 1.7 : 1.3}"/>`);
    parts.push(text(mark ? -7 : 0, line + 28, label, small ? 16 : 18, ink, true));
    if (mark) parts.push(text(w / 2 - 17, line + 29, mark, 19, ink, true));
    parts.push(text(0, line + 50, n.value, small ? 13.5 : 15, '#526362'));
    if (result) {
      const value = result.metric ? result.metric + ' ' + format(result.b) : 'Δ ' + format(result.max);
      parts.push(text(0, 71, value, 14, changed ? gold : '#617671', true));
    }
    parts.push('</g>');
  }
  return parts.join('') + '</svg>';
}
