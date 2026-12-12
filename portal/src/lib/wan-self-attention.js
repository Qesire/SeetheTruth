// All model values come from the existing 51-node Wan preset. The only extra
// arithmetic is a readout of the difference between two accepted records.
const preset = 'nd_wan_adaln_self_gated';
const slice = (record, id) => {
  const step = record.session.trace.steps.find(s => s.id === id);
  if (!step) throw new Error('缺少计算节点 ' + id);
  return step.values[0][0];
};
function verify(core, record) {
  if (!record.numericOk || record.evidence !== 'SYNTHETIC_NUMERIC' ||
      !record.graph.nodes.some(n => n.id === 'q_rope' && n.kind === 'nd_wan_rope3d') ||
      !core.replayGraph(record).reproduced) throw new Error('自注意力计算图复跑失败');
  return record;
}
function checkIndex(index, limit) {
  if (!Number.isInteger(index) || index < 0 || index >= limit) throw new RangeError('索引越界');
}

export function baseline(core) {
  return verify(core, core.openPreset(preset, {numeric: true}));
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
  const zero = () => [[values.map(row => row.map(() => 0))]];
  input.kind = 'nd_parameter';
  input.params = { values: [[values]], optimizer: { t: 0, m: zero(), v: zero() } };
  return verify(core, core.inspectGraph(graph, { numeric: true, id: 'portal_wan-self-attention' }));
}

// The studio normally arranges the preset when it loads it. A handoff
// preserves coordinates, so apply that same layout before sealing the graph.
export function editableSnapshot(core, snapshots, graphLayout, accepted) {
  const graph = graphLayout.layout(accepted.graph);
  const laidOut = verify(core, core.inspectGraph(graph, {numeric: true, id: accepted.id}));
  return snapshots.create(core, laidOut, 'Wan 自注意力单点干预');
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
