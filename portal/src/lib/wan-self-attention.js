// Keep both branches on the same native Wan graph. Visual explanations
// reconstruct individual reductions and verify them against recorded tensors.
const preset = 'nd_wan_adaln_self_gated';
const slice = (record, id) => {
  const step = record.session.trace.steps.find(s => s.id === id);
  if (!step) throw new Error('缺少计算节点 ' + id);
  return step.values[0][0];
};
function verify(core, record) {
  if (!record.numericOk || record.evidence !== 'SYNTHETIC_NUMERIC' ||
      !['q_rope', 'k_rope'].every(id => record.graph.nodes.some(n => n.id === id &&
        (n.kind === 'nd_wan_rope3d' || (n.kind === 'nd_scale' && n.params.factor === 1)))) ||
      !record.graph.nodes.some(n => n.id === 'after_self' && n.kind === 'nd_broadcast_add') ||
      !core.replayGraph(record).reproduced) throw new Error('自注意力计算图复跑失败');
  return record;
}
function checkIndex(index, limit) {
  if (!Number.isInteger(index) || index < 0 || index >= limit) throw new RangeError('索引越界');
}

export function baseline(core) {
  return verify(core, core.openPreset(preset, {numeric: true}));
}

export function parameter(node, values) {
  const zero = () => [[values.map(row => row.map(() => 0))]];
  node.kind = 'nd_parameter';
  node.params = { values: [[values]], optimizer: { t: 0, m: zero(), v: zero() } };
}

// Change the same condition on both sides of the input edit. Identity replaces
// rotation on Q and K together. Adjusting e2 before mod2 keeps the real gate,
// projection, and skip nodes active, including in a transported snapshot.
export function condition(core, base, rotate = true, gate = 1) {
  if (typeof rotate !== 'boolean' || ![-1, 0, 1].includes(gate)) throw RangeError('未知对照');
  if (rotate && gate === 1) return base;
  const graph = structuredClone(base.graph);
  const node = id => graph.nodes.find(n => n.id === id);
  if (!rotate) for (const id of ['q_rope', 'k_rope']) {
    Object.assign(node(id), {kind: 'nd_scale', params: {factor: 1}});
  }
  if (gate !== 1) {
    const bias = slice(base, 'mod2')[0];
    parameter(node('e2'), slice(base, 'e2_sum').map(row => row.map((g, d) => gate * g - bias[d])));
  }
  return verify(core, core.inspectGraph(graph, {numeric: true, id: 'portal_wan-self-attention'}));
}

export function intervene(core, original, j, mode, amount) {
  checkIndex(j, 8);
  if (!['channel', 'row'].includes(mode) || ![-2, 0, 1, 2].includes(amount)) {
    throw new RangeError('未知干预');
  }
  const graph = structuredClone(original.graph);
  const input = graph.nodes.find(node => node.id === 'attention_input');
  const values = structuredClone(slice(original, 'attention_input'));
  values[j] = values[j].map((x, d) => x + (mode === 'row' || d === 0 ? amount : 0));
  // Replace only the seeded source with the actual edited tensor. The rest of
  // the preset, including residual bypass, remains connected to the same node.
  parameter(input, values);
  return verify(core, core.inspectGraph(graph, { numeric: true, id: 'portal_wan-self-attention' }));
}

// The studio normally arranges the preset when it loads it. A handoff
// preserves coordinates, so apply that same layout before sealing the graph.
export function editableSnapshot(core, snapshots, graphLayout, accepted, title = 'Wan 自注意力单点干预') {
  const graph = graphLayout.layout(accepted.graph);
  const laidOut = verify(core, core.inspectGraph(graph, {numeric: true, id: accepted.id}));
  return snapshots.create(core, laidOut, title);
}

export function compare(before, after, i, channel) {
  checkIndex(i, 8);
  checkIndex(channel, 6);
  const read = r => ({
    logits: slice(r, 'scaled')[i], prob: slice(r, 'prob')[i],
    value: slice(r, 'v_heads').map(row => row[channel]),
    context: slice(r, 'context')[i][channel],
    input: slice(r, 'attention_input')[i][channel],
    gate: slice(r, 'e2_sum')[i][channel],
    projected: slice(r, 'out')[i][channel],
    residual: slice(r, 'after_self')[i][channel],
  });
  const a = read(before), b = read(after);
  const weightTerm = a.prob.reduce((sum, p, j) => sum + (b.prob[j] - p) * a.value[j], 0);
  const valueTerm = b.prob.reduce((sum, p, j) => sum + p * (b.value[j] - a.value[j]), 0);
  const contextDelta = b.context - a.context;
  const residualDelta = b.residual - a.residual;
  const write = b.gate * (b.projected - a.projected);
  const changed = (x, y) => x.filter((v, j) => Math.abs(v - y[j]) > 1e-10).length;
  const scoresChanged = changed(a.logits, b.logits);
  const weightsChanged = changed(a.prob, b.prob);
  if (a.gate !== b.gate || !(Math.abs(weightTerm + valueTerm - contextDelta) < 1e-10) ||
      !(Math.abs(write + b.input - a.input - residualDelta) < 1e-10)) throw new Error('差分复核失败');
  return { a, b, weightTerm, valueTerm, contextDelta, write, residualDelta, scoresChanged, weightsChanged };
}

const sum = xs => xs.reduce((s, x) => s + x, 0);
const dot = (xs, ys) => sum(xs.map((x, k) => x * ys[k]));
const norm = xs => Math.sqrt(dot(xs, xs) / xs.length + 1e-6);
function equal(a, b, stage) {
  if (!(Math.abs(a - b) < 1e-10)) throw Error(stage + ' 未通过复核');
}

// A local view of the accepted trace. In the engine vectors multiply weights
// on the right. The exposition uses column vectors, so W[d,c] is stored [c][d].
function edge(record, i, j, d) {
  const t = Object.fromEntries(record.session.trace.steps.map(step => [step.id, step.values[0][0]]));
  const r = t.attention_input[j], mu = sum(r) / r.length;
  const sigma = norm(r.map(x => x - mu));
  const n = t.norm1[j], u = t.conditioned[j];
  const scale = 1 + t.e1_sum[j][d], shift = t.e0_sum[j][d];
  equal((r[d] - mu) / sigma, n[d], 'LN1');
  equal(n[d] * scale + shift, u[d], 'AdaLN');
  const projections = {};
  for (const l of ['q', 'k', 'v']) {
    const weights = t['w_' + l].map(row => row[d]);
    const products = u.map((x, c) => x * weights[c]);
    const bias = t['b_' + l][0][d], vector = t[l + '_bias'][j];
    const rms = l === 'v' ? 1 : norm(vector);
    const gamma = l === 'v' ? 1 : t['gamma_' + l][0][d];
    const head = t[l + '_heads'][j];
    equal(sum(products) + bias, vector[d], l + ' 投影');
    equal(vector[d] * gamma / rms, head[d], l + ' 拆头');
    projections[l] = {weights, products, bias, vector, rms, gamma, head};
  }
  const axes = [0, 2, 4].map(c => {
    const pair = (name, pos) => t[name][pos].slice(c, c + 2);
    const q = pair('q_heads', i), k = pair('k_heads', j);
    const qr = pair('q_rope', i), kr = pair('k_rope', j);
    return {q, k, qr, kr, raw: dot(q,k), rotated: dot(qr,kr)};
  });
  const score = sum(axes.map(axis => axis.rotated)) / Math.sqrt(6);
  equal(score, t.scaled[i][j], '三轴点积');
  const mass = t.scaled[i].map(Math.exp);
  const denominator = sum(mass);
  mass.forEach((value, k) => equal(value / denominator, t.prob[i][k], 'Softmax'));
  const weighted = t.prob[i].map((p, k) => p * t.v_heads[k][d]);
  equal(sum(weighted), t.context[i][d], '加权和');
  const mix = t.context[i].map((x, c) => x * t.w_o[c][d]);
  equal(sum(mix) + t.b_o[0][d], t.out[i][d], '输出投影');
  equal(t.out[i][d] * t.e2_sum[i][d] + t.attention_input[i][d], t.after_self[i][d], '残差');
  return {t, r, mu, sigma, n, u, scale, shift, projections, axes, mass, denominator, weighted, mix};
}

export function inspectEdge(before, after, i, j, d) {
  checkIndex(j, 8);
  const diff = compare(before, after, i, d);
  const old = edge(before, i, j, d), next = edge(after, i, j, d);
  const {a, b} = diff;
  const weights = a.prob.map((p,k) => (b.prob[k] - p) * a.value[k]);
  const values = b.prob.map((p,k) => p * (b.value[k] - a.value[k]));
  const contributions = next.mix.map((x,c) => x - old.mix[c]);
  const projected = sum(contributions);
  const bypass = b.input - a.input;
  const denominatorRatio = next.denominator / old.denominator;
  equal(projected, b.projected - a.projected, '通道混合');
  equal(projected * b.gate + bypass, diff.residualDelta, '旁路');
  if (i !== j) {
    const Z = 1 + a.prob[j] * Math.expm1(b.logits[j] - a.logits[j]);
    equal(denominatorRatio, Z, '分母比');
    equal((b.prob[j] - a.prob[j]) * (a.value[j] - a.context) / (1 - a.prob[j]), diff.weightTerm, '重分配');
    equal(b.prob[j] * (b.value[j] - a.value[j]), diff.valueTerm, '内容');
  }
  return {old, next, diff, i, j, d, weights, values, contributions, projected, bypass, denominatorRatio};
}

// Independent two-group probe of the *normalization only*. Reuse the same
// native RMSNorm for both the full row and the alternative head-local rule.
export function headProbe(nd, amplitude) {
  if (!Number.isFinite(amplitude) || amplitude < 0 || amplitude > 5) throw RangeError('幅值越界');
  const run = row => nd.wanQKWeightedRMSNorm4([[[row]]], [[[row.map(() => 1)]]])[0][0][0];
  const first = [1, 1], second = [amplitude, amplitude], all = first.concat(second);
  const full = run(all), local = run(first).concat(run(second));
  equal(full[0], 1 / norm(all), '双头对照');
  return {all, full, local, rms: norm(all)};
}

// Compare three reconstructions on the same query, leaving all other keys
// untouched. 'live' pairs the edited key with its horizontal neighbour.
export function mergeProbe(nd, view, mode) {
  if (!['equal','skew','live'].includes(mode)) throw RangeError('未知合并实验');
  const live = mode === 'live';
  const s = live ? view.diff.b.logits : (mode === 'equal' ? [0,0,0] : [Math.log(1.5),Math.log(.5),0]);
  const v = live ? view.diff.b.value : [0,2,4];
  const a = live ? view.j : 0, b = a ^ 1;
  const outside = s.map((_,k) => k).filter(k => k !== a && k !== b);
  const read = (scores, data) => dot(nd.softmaxLast([[[scores]]])[0][0][0], data);
  const evaluate = (score, value) => read([score, ...outside.map(k => s[k])], [value, ...outside.map(k => v[k])]);
  const ma = Math.exp(s[a]), mb = Math.exp(s[b]), mass = ma + mb;
  const numerator = ma * v[a] + mb * v[b], avg = (v[a]+v[b]) / 2;
  const exact = read(s, v), naive = evaluate((s[a]+s[b])/2, avg);
  const counted = evaluate((s[a]+s[b])/2 + Math.log(2), avg);
  const corrected = evaluate(Math.log(mass), avg), restored = evaluate(Math.log(mass), numerator/mass);
  equal(restored, exact, '合并分子与分母');
  if (live) equal(exact, view.diff.b.context, '当前查询');
  return {a, b, ma, mb, va:v[a], vb:v[b], mass, numerator, avg, exact, naive, counted, corrected, restored};
}

// Flatten only for layout. The native coordinate inspector takes the full
// original rank, notably [1,8,1,6] before the permute and [1,1] for the loss.
export function tensorSlice(core, before, after, stepId, index) {
  const source = core.observe(after).sources.find(s => s.kind === 'tensor_computation');
  const step = source.steps.find(s => s.id === stepId);
  if (!step) throw RangeError('未知图节点');
  const {shape, dependencies} = step;
  const size = shape.reduce((x,y) => x*y, 1);
  checkIndex(index,size);
  let offset=index;
  const coordinate=shape.map(() => 0);
  for (let k=shape.length-1; k>=0; k--) {
    coordinate[k]=offset%shape[k];
    offset=Math.floor(offset/shape[k]);
  }
  const read = record => {
    const proof=core.inspectObservationStep(record, {kind:'tensor_computation', stepId, coordinate});
    if (!proof.replayVerified) throw Error('节点复跑失败');
    const values=record.session.trace.steps.find(s => s.id===stepId).values.flat(Infinity);
    equal(values[index],proof.detail.value,'逐点读取');
    return values;
  };
  const a=read(before), b=read(after);
  return {shape, dependencies, coordinate, a, b, index, changes:b.map((v,k)=>v-a[k])};
}

// Number of changed components per position, grouped by the *output* row.
// In particular, a changed key is one column in the score matrix.
export function propagation(view) {
  const rows = [
    ['attention_input', '输入 r', 'input'], ['norm1','归一化 n','input'],
    ['conditioned','调制 u','input'], ['q_heads','查询 Q','projection'],
    ['k_heads','键 K','projection'], ['v_heads','值 V','projection'],
    ['q_rope','旋转 Q','rotation'], ['k_rope','旋转 K','rotation'],
    ['scaled','分数 s','softmax'], ['prob','权重 p','softmax'],
    ['context','读出 o','readout'], ['out','投影 y','write'],
    ['gated_attention','门控分支','write'], ['after_self','残差','write']
  ];
  return rows.map(([id,name,anchor])=>{
    const old=view.old.t[id], next=view.next.t[id];
    const counts=next.map((row,p)=>row.filter((x,c)=>Math.abs(x-old[p][c])>1e-10).length);
    return {id,name,anchor,counts,width:old[0].length};
  });
}
