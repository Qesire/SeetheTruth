// Traverse the source program, independently of screen position. Logical
// bands group independent branches; offsets resolve their evaluation order.
const zones = ['request', 'entry', 'block', 'output', 'decode'];

export function executionClock(tree, rows) {
  const { step, layer, spec } = tree;
  const lists = Object.fromEntries(zones.map(zone => [zone, []]));
  const offsets = new Map();
  // The integer axis counts bands of operations. Source-adjacent branches
  // share a band; a read always appears in a strictly later band.
  const ticks = Object.fromEntries(zones.map(zone => [zone, []]));
  const round = new Map();
  for (const row of rows) {
    const perZone = new Map();
    for (const n of row) if (!n.jump) {
      if (!perZone.has(n.zone)) {
        perZone.set(n.zone,ticks[n.zone].length);
        ticks[n.zone].push(n.id);
      }
      round.set(n.id,perZone.get(n.zone));
    }
  }
  for (const n of rows.flat()) {
    if (n.jump) continue;
    const list = lists[n.zone];
    offsets.set(n.id, list.length);
    list.push(n.id);
  }
  const { request, entry, block, output, decode } = lists;
  const callLength = entry.length + block.length * spec.layers + output.length;
  const callStart = k => request.length + k * callLength;
  const blockStart = (k, l) => callStart(k) + entry.length + block.length * l;
  const decodeStart = callStart(spec.calls);
  const total = decodeStart + decode.length;
  const layerTicks = ticks.block.length;
  const callTicks = ticks.entry.length + layerTicks * spec.layers + ticks.output.length;
  const tickCount = ticks.request.length + callTicks * spec.calls + ticks.decode.length;
  const callTick = k => ticks.request.length + k*callTicks;
  const layerTick = (k,l) => callTick(k)+ticks.entry.length+l*layerTicks;
  function tickOf(id,k=step,l=layer) {
    if (!round.has(id) || !Number.isInteger(k) || !Number.isInteger(l) ||
        k<0 || k>=spec.calls || l<0 || l>=spec.layers) return -1;
    const base = { request:0, entry:callTick(k), block:layerTick(k,l),
      output:layerTick(k,spec.layers), decode:callTick(spec.calls) };
    return base[tree.records.get(id).zone]+round.get(id);
  }
  function at(index) {
    if (!Number.isInteger(index) || index < 0 || index >= total) return null;
    const point = (zone, i, k, l) => ({ id: lists[zone][i], step: k, layer: l, zone, index });
    if (index < request.length) return point('request', index, 0, 0);
    if (index >= decodeStart) return point('decode', index - decodeStart, spec.calls - 1, spec.layers - 1);
    const k = Math.floor((index - request.length) / callLength);
    const i = index - callStart(k);
    if (i < entry.length) return point('entry', i, k, 0);
    const j = i - entry.length;
    if (j >= block.length * spec.layers) return point('output', j - block.length * spec.layers, k, spec.layers - 1);
    return point('block', j % block.length, k, Math.floor(j / block.length));
  }
  function indexOf(id, k = step, l = layer) {
    if (!offsets.has(id) || !Number.isInteger(k) || k < 0 || k >= spec.calls ||
        !Number.isInteger(l) || l < 0 || l >= spec.layers) return -1;
    const base = { request: 0, entry: callStart(k), block: blockStart(k, l),
      output: blockStart(k, spec.layers), decode: decodeStart };
    return base[tree.records.get(id).zone] + offsets.get(id);
  }
  function tickAt(index) {
    const p = at(index);
    return p ? tickOf(p.id,p.step,p.layer) : -1;
  }
  function atTick(tick) {
    if (!Number.isInteger(tick) || tick<0 || tick>=tickCount) return null;
    // Lower bound, so parallel branches are entered at their first sibling.
    let lo=0, hi=total-1;
    while (lo < hi) {
      const mid = (lo+hi)>>>1;
      if (tickAt(mid)<tick) lo=mid+1;
      else hi=mid;
    }
    return at(lo);
  }
  for (const n of tree.leaves) {
    if (n.jump?.unit === 'step') {
      n.first = callStart(n.jump.index);
      n.last = n.first + callLength - 1;
    } else if (n.jump?.unit === 'layer') {
      n.first = blockStart(step, n.jump.index);
      n.last = n.first + block.length - 1;
    } else {
      n.first = n.last = indexOf(n.id);
    }
  }
  for (const n of tree.records.values()) if (n.group) {
    const members = n.children.map(id => tree.records.get(id));
    n.first = Math.min(...members.map(m => m.first));
    n.last = Math.max(...members.map(m => m.last));
  }
  return { lists, total, at, indexOf, callLength, blockLength:block.length,
    ticks, tickCount, tickOf, tickAt, atTick, callTicks, layerTicks };
}

// Serial traversal and tensor handoff are different operations. A handoff
// changes the instantiated copy only at a real state boundary.
export function handoffs(tree, id) {
  const { layer, step, spec, model } = tree;
  const wan = model === 'wan';
  const more = layer + 1 < spec.layers;
  const next = step + 1 < spec.calls;
  const link = (id, label, k = step, l = layer) => ({ id, label, step: k, layer: l });
  switch (id) {
    case 'residual':
      return [layer ? link('afterFFN', '上一层的写回', step, layer - 1) : link('patch', '本次预测的入口')];
    case 'afterFFN':
      return [more ? link('residual', '下一层的输入', step, layer + 1) : link('final', '进入输出头')];
    case 'patch':
      return [link('residual', '送进第 1 层', step, 0)];
    case 'final':
      return [link('afterFFN', '回看末层写回', step, spec.layers - 1)];
    case 'concat': case 'video': case 'audio':
      return [step ? link(id === 'audio' ? 'nextA' : 'nextV', '上一轮写入的目标', step - 1, spec.layers - 1)
        : link('noise', '回到初始噪声', 0, 0)];
    case 'nextV': case 'nextA': {
      const audio = id === 'nextA';
      return [next ? link(audio ? 'audio' : wan ? 'concat' : 'video', '下一轮读取此状态', step + 1, 0)
        : link(audio ? 'mono' : wan ? 'decode0' : 'unpack', '末步完成，进入解码', step, spec.layers - 1)];
    }
    case 'decode0': case 'unpack': case 'mono':
      return [link(id === 'mono' ? 'nextA' : 'nextV', '回看末次更新', spec.calls - 1, spec.layers - 1)];
    default: return [];
  }
}

export function timeLabel(tree, node) {
  const { step: k, layer: l } = tree;
  if (node.group && tree.records.get(node.children[0]).jump)
    return (tree.records.get(node.children[0]).jump.unit === 'step' ? '' : '预测 ' + (k + 1) + ' · ') + node.label;
  if (node.jump) return node.jump.unit === 'step'
    ? '预测 ' + (node.jump.index + 1) : '预测 ' + (k + 1) + ' · 第 ' + (node.jump.index + 1) + ' 层';
  if (node.zone === 'request') return '请求准备 · 每次请求一次';
  if (node.zone === 'decode') return '末步 ' + tree.spec.calls + ' 之后';
  if (node.zone === 'block') return '预测 ' + (k + 1) + ' · 第 ' + (l + 1) + ' 层';
  return '预测 ' + (k + 1) + (node.zone === 'entry' ? ' · 进入主干前' : ' · 末层读出与采样');
}

// A folded subtree can interleave with an independent branch. Never describe
// every intervening instruction as a member of that subtree.
export function timeSpans(tree, members) {
  const spans = [];
  const items = members.map(id => tree.records.get(id)).sort((a, b) => a.first - b.first);
  for (const { first, last } of items) {
    const prev = spans.at(-1);
    if (prev && prev[1] + 1 === first) prev[1] = last;
    else spans.push([first, last]);
  }
  return spans;
}
