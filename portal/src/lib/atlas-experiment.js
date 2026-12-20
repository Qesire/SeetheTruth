import { parameter } from './wan-self-attention.js';
import { executeAttentionCase } from './h3-execution-contract.js';
import { experimentShape } from './atlas-observation.js';

// A binding identifies a teaching tensor, never a weight or activation of
// the model/layer currently being illustrated.
export const interventions = {
  wan: [
    { id: 'channel', label: '层输入第 3 行，第 1 维 +1', focus: 'conditioned' },
    { id: 'row', label: '层输入第 3 行，整行 +1', focus: 'afterSelf' },
    { id: 'rope', label: '取消 Q 与 K 的旋转', focus: 'prob' },
    { id: 'padding', label: '让补零行参与注意力', focus: 'context' },
    { id: 'text', label: '文本第 1 行，第 1 维 +1', focus: 'crossprob' },
    { id: 'ffn', label: '关闭前馈写回门', focus: 'afterFFN' },
  ],
  h3: [{ id: 'prune', label: '移除视频键 V:1', focus: 'prob' }],
};

function verify(core, a, b) {
  if (!core.replay(a).reproduced || !core.replay(b).reproduced ||
      !core.compareRecords(a, b).replayVerified) throw Error('无法复现两次执行');
}

function wanBlock(core, edit) {
  const base = core.openPreset('nd_wan_i2v_full_block', { numeric: true });
  const steps = record => new Map(record.session.trace.steps.map(s => [s.id, s]));
  const original = steps(base);
  const graph = structuredClone(base.graph);
  const node = id => graph.nodes.find(n => n.id === id);
  const matrix = id => structuredClone(original.get(id).values[0][0]);
  if (edit === 'rope') {
    for (const id of ['q_rope', 'k_rope']) Object.assign(node(id), { kind: 'nd_scale', params: { factor: 1 } });
  } else if (edit === 'ffn') {
    const bias = matrix('mod5')[0];
    parameter(node('e5'), matrix('e5').map(() => bias.map(x => -x)));
  } else {
    const id = edit === 'text' ? 'text_context' : 'attention_input';
    const m = matrix(id);
    const row = edit === 'text' ? 0 : 2;
    m[row] = m[row].map((v, d) => v + (edit === 'row' || d === 0 ? 1 : 0));
    parameter(node(id), m);
  }
  const current = core.inspectGraph(graph, { numeric: true, id: base.id });
  if (![base, current].every(r => r.numericOk && r.evidence === 'SYNTHETIC_NUMERIC')) throw Error('教学计算未通过检查');
  verify(core, base, current);
  const observed = core.observe(current).sources.find(s => s.kind === 'tensor_computation');
  const probes = new Map();
  for (const [id, step] of steps(current)) {
    const before = original.get(id).values?.flat(Infinity);
    const after = step.values?.flat(Infinity);
    if (!before || !after || !after.length || before.length !== after.length) continue;
    const deltas = after.map((x, i) => x - before[i]);
    const peak = deltas.reduce((p, v, i) => Math.abs(v) > Math.abs(deltas[p]) ? i : p, 0);
    const max = Math.abs(deltas[peak]);
    if (!Number.isFinite(max)) throw Error('出现非有限数值');
    const coordinate = step.shape.map((size, axis) => Math.floor(peak /
      step.shape.slice(axis + 1).reduce((a, b) => a * b, 1)) % size);
    probes.set(id, { id, max, coordinate, deltas, shape: step.shape, a: before[peak], b: after[peak] });
  }
  if (!observed?.steps.some(s => s.id === 'after_ffn')) throw Error('缺少前馈写回观测');
  return { current, probes, scope: 'Wan 教学块 · 视频 8 行，文本 4 行，行宽 6', trace: observed.steps.length };
}

function jointRead(core) {
  const demo = executeAttentionCase({ case: 'prune_video' });
  const run = (rows, expected) => {
    const record = core.executeLab('paper', 'online_attention', {
      q: [demo.query], k: rows.map(r => r.key), v: rows.map(r => [r.value]), chunk: 2,
    });
    const { runningMax, normalizer } = record.value.rows[0];
    const z = normalizer * Math.exp(runningMax);
    if (Math.abs(z - expected.denominator) > 1e-9 ||
        Math.abs(record.value.output[0][0] - expected.output) > 1e-9) throw Error('联合归一化交叉检查失败');
    return record;
  };
  const base = run(demo.rows, demo.dense);
  const current = run(demo.rows.filter(r => r.kept), demo.current);
  verify(core, base, current);
  const probes = new Map();
  const share = { a: demo.dense.audioShare, b: demo.current.audioShare, metric: '音频份额' };
  const output = { a: base.value.output[0][0], b: current.value.output[0][0], metric: '读取值' };
  probes.set('prob', share);
  probes.set('context', output);
  return { current, demo, probes, scope: 'H3 教学算例 · 单查询，头宽 2，标量 V' };
}

// Two query classes make the dilution from identical padding unequal.
// The control and intervention use the exact same valid rows. Only the
// passed K/V prefix changes, matching the length branch in attention.py.
function paddingRead(core,m) {
  const n=8;
  if (!Number.isInteger(m)||m<1||m>n) throw RangeError('有效键值行数应在 1 至 8 之间');
  const q=Array.from({length:n},(_,i)=>i%2?[0,1]:[1,0]);
  const k=q.map((_,i)=>i<m?[Math.SQRT2*Math.log(2),0]:[0,0]);
  const v=q.map((_,i)=>[i<m?i+1:0]);
  const run=end=>core.executeLab('paper','online_attention',{q,k:k.slice(0,end),v:v.slice(0,end),chunk:2});
  const base=run(m),current=run(n);
  verify(core,base,current);
  const normalizer=(record,i)=>{
    const {normalizer:z,runningMax}=record.value.rows[i];
    return z*Math.exp(runningMax);
  };
  const rows=q.map((_,i)=>{
    const before=base.value.output[i][0], after=current.value.output[i][0];
    const z=normalizer(base,i), total=normalizer(current,i), w=i%2?1:2;
    const numerator=w*m*(m+1)/2;
    // Closed forms for this single synthetic input, separate from the
    // native runner's chunked, log-rescaled algorithm.
    const errors=[z-m*w,total-(m*w+n-m),before-(m+1)/2,after-numerator/(m*w+n-m)];
    if (!errors.every(x=>Number.isFinite(x)&&Math.abs(x)<1e-10)) throw Error('有效长度实验与解析结果不符');
    return {before,after,z,total,share:(total-z)/total};
  });
  const first=rows[0];
  const probes=new Map([
    ['prob',{a:0,b:first.share,metric:'首行补位份额'}],
    ['context',{a:first.before,b:first.after,metric:'首行读出'}],
  ]);
  const padding={kind:'padding',m,n,rows};
  return {current,base,padding,probes,scope:`Wan 长度算例 · N = ${n} · M = ${m} · 头宽 2，标量 V`};
}

export function runExperiment(core, model, id, valid=6) {
  const edit = interventions[model]?.find(n => n.id === id);
  if (!edit) throw RangeError('该模型不支持此干预');
  const result = id==='padding' ? paddingRead(core,valid) : model === 'wan' ? wanBlock(core, id) : jointRead(core);
  return { ...result, edit, shape: experimentShape(result) };
}
