// Mathematical equivalence is indexed separately from execution edges.
// The small icons encode a shape, so colour is never the only identifier.
export const structures = [
  {
    id: 'reuse', stage: 'encode', name: '条件复用', formula: 'c = E(y)', color: '#15655e', tint: '#daeee6',
    icon: 'M4 12h6m0 0c5 0 2-7 9-7m-9 7c5 0 2 7 9 7M17 3h4v4m-4 10h4v4M2 10h4v4H2z',
    prompt: '下一轮仍能使用哪份条件？', wan: 't526', h3: 'condition',
    rule: '复用取决于输入和参数是否相同。固定的编码与随后每层生成的键值有不同的有效期。',
  },
  {
    id: 'address', stage: 'entry', name: '坐标变换', formula: 'Rᵢᵀ Rⱼ', color: '#275e99', tint: '#e1ecf9',
    icon: 'M4 4v16h16M5 19 17 6m-5 0h5v5M5 9a10 10 0 0 1 10 10',
    prompt: '行号变了，注意力仍能认出原位置吗？', wan: 'qrope', h3: 'qrope',
    rule: '索引搬动数据。相位由原坐标决定。重排行时要一起搬动位置、角色、掩码以及键值配对。',
  },
  {
    id: 'projection', stage: 'entry', name: '线性投影', formula: 'y = Wx + b', color: '#74509a', tint: '#eee5f7',
    icon: 'M3 4 20 8M3 12h17M3 20 20 16M3 3v18m17-14v10',
    prompt: '合头以后，哪些扰动不再可见？', wan: 'out', h3: 'out',
    rule: '两个输入之差落在投影矩阵的核里时，偏置相同的两次输出相等。维度只给出核维数的界。',
  },
  {
    id: 'norm', stage: 'attention', name: '行归一化', formula: 'N(x)', color: '#98523d', tint: '#f8e6dd',
    icon: 'M2 12h20M5 5v14m7-11v8m7-13v18',
    prompt: '整行平移时，哪条支路还带着变化？', wan: 'norm', h3: 'norm',
    rule: '先确认归一化沿哪些轴计算。LayerNorm 会消去同一行的公共偏移，RMSNorm 一般保留它。',
  },
  {
    id: 'mass', stage: 'attention', name: '加权读出', formula: 'o = U / Z', color: '#8a4a70', tint: '#f4e3ee',
    icon: 'M3 4c9 0 6 8 13 8M3 20c9 0 6-8 13-8M3 12h18m-4-4 4 4-4 4',
    prompt: '删掉视频键，音频份额为何会变？', wan: 'prob', h3: 'prob',
    rule: '每个查询、每个头有自己的分母。只有参加同一次归一化的键才会争夺这份权重。',
  },
  {
    id: 'gate', stage: 'write', name: '门控残差', formula: 'r + g ⊙ f', color: '#835905', tint: '#f5ebce',
    icon: 'M2 12h20m-4-4 4 4-4 4M4 12V4h12v8m-3-3 6 6m0-6-6 6',
    prompt: '关闭一次写回，哪份状态能原样通过？', wan: 'ffgate', h3: 'ffgate',
    rule: '分支先算出更新，门决定写回多少。残差的旧值另走旁路。Wan 的交叉注意力直接相加。',
  },
  {
    id: 'relay', stage: 'write', name: '跨层传递', formula: 'J₂ J₁', color: '#256b7b', tint: '#dbedf1',
    icon: 'M3 5h5v5H3zM16 14h5v5h-5zM8 8c6 0 2 9 8 9m-4-4 4 4-4 4',
    prompt: '某一行的改写，最早何时能传到另一行？', wan: 'afterFFN', h3: 'afterFFN',
    rule: '逐行前馈的导数按行分块。跨行传播需要后续读取者，末层的写回只能继续进入输出头。',
  },
  {
    id: 'advance', stage: 'loop', name: '状态推进', formula: 'x + Δt v', color: '#475b99', tint: '#e4e9f8',
    icon: 'M2 19h6v-7h7V5h7M2 14 13 3m-5 0h5v5',
    prompt: '这一步留下什么，下一步从哪里接手？', wan: 'nextV', h3: 'nextV',
    rule: '速度乘上有符号的步长，才是潜变量的增量。H3 的声音和画面各自更新，条件行留在循环外。',
  },
  {
    id: 'support', stage: 'decode', name: '重建范围', formula: 'y = D(z)', color: '#516d36', tint: '#e8efdb',
    icon: 'M3 9h6v6H3zM9 9l8-6m-8 12 8 6M17 3h4v18h-4zM9 12h8',
    prompt: '一个潜位置的变化能到达哪些输出？', wan: 'decode0', h3: 'unpack',
    rule: '反分块把元素放回原位，后面的学习算子会混合邻域。可到达的输出范围只给出影响上界。',
  },
].map((item, index) => ({ ...item, number: String(index + 1).padStart(2, '0'), slug: 'atlas-' + item.id }));

export const mathById = new Map(structures.map(s => [s.id, s]));
export const domainEssays = [
  { id: 'layers', name: '跨层延续', family: 'relay', prompt: '第 21 层把什么交给第 22 层？',
    formula: 'X → X′', color: '#29629a', tint: '#e3eef9', wan: 'afterFFN', h3: 'afterFFN', field: 'main' },
  { id: 'modules', name: '模块闭包', family: 'mass', prompt: '一段计算要保留哪些入口和出口？',
    formula: 'Q, K, V → O', color: '#8e4b10', tint: '#f7ebd8', wan: 'prob', h3: 'prob', field: 'attention' },
  { id: 'modalities', name: '跨模态读取', family: 'mass', prompt: '共同读取之后，哪些行能活到下一轮？',
    formula: 'Pₘₙ Vₙ', color: '#7948aa', tint: '#ede4f8', wan: 'crossprob', h3: 'prob', field: 'audio' },
].map((n,i) => ({...n, number: String(structures.length+i+1), slug:'atlas-'+n.id, rule: '几何结构与生命周期'}));
export const essays = [...structures, ...domainEssays];
export const essayById = new Map(essays.map(s => [s.id, s]));

export function essayRequest(n, model) {
  const request = { model, math: n.family || n.id, op: n[model] };
  if (!n.family) return request;
  const field = model === 'wan' && n.field === 'audio' ? 'text' : n.field;
  return { ...request, field, layer: 20, level: n.id === 'modules' ? 'math' : 'continuity' };
}
export const mathByStage = new Map();
for (const item of structures) {
  if (!mathByStage.has(item.stage)) mathByStage.set(item.stage, []);
  mathByStage.get(item.stage).push(item);
}

// An eased transfer function for both canvases. Fractional zoom, dragging
// and interrupted gestures must not depend on the previous animation state.
export function smooth(lo, hi, value) {
  const x = Math.min(1, Math.max(0, (value - lo) / (hi - lo)));
  return x * x * (3 - 2 * x);
}

export const overviewAlpha = (scale, minimum) => 1 - smooth(1.02, 1.57, scale / minimum);

export function layerWeights(z) {
  const math = 1 - smooth(.63, .95, z);
  const source = smooth(1.31,1.41,z);
  // The weighted depth drives the shared parent/child geometry.
  const abstract = z < .79;
  const continuity = 1 - smooth(.40, .60, z);
  const stack = 1 - smooth(.22,.36,z);
  return {
    math: math - continuity, continuity: continuity - stack, stack, ops: 1 - math - source, source,
    level: z < .29 ? 'stack' : z < .5 ? 'continuity' : abstract ? 'math' : z>=1.36 ? 'source' : 'ops',
    figures: abstract && z >= .5 ? 1 : 0,
    labels: abstract || z>=1.36 ? 0 : 1,
    contours: 1 - smooth(.89, 1.13, z),
    abstract,
  };
}

export function structureURL(base, model, key, step = 0, layer = 0, op = '') {
  const q = new URLSearchParams({ model, math: key, step: String(step + 1), layer: String(layer + 1) });
  if (op) q.set('op', op);
  return base + '?' + q;
}
export function essayURL(base, item, model) {
  const { math, layer, op, field, level } = essayRequest(item, model);
  const url = structureURL(base,model,math,0,layer,op);
  return field ? url + '&field=' + field + '&level=' + level : url;
}

// file:// documents may only replace the fragment of their URL. Keep the
// same query grammar offline while leaving article anchors alone.
export function executionSearch(url) {
  return url.protocol==='file:' && url.hash.startsWith('#atlas?') ? url.hash.slice(6) : url.search;
}
export function replaceExecution(params) {
  const url=new URL(location.href);
  if (url.protocol==='file:') {
    url.hash=params.has('math') || new URLSearchParams(url.search).has('math') ? 'atlas?'+params : '';
  } else url.search=params.toString();
  if (url.href!==location.href) {
    try { window.history.replaceState(window.history.state,'',url); } catch { /* Embedded preview. */ }
  }
}
export function mathRequest(search) {
  const q = new URLSearchParams(search);
  const model = q.get('model');
  const math = q.get('math');
  if (!['wan', 'h3'].includes(model) || !mathById.has(math)) return null;
  const integer = field => {
    const v = Number(q.get(field));
    return Number.isSafeInteger(v) && v > 0 ? v - 1 : 0;
  };
  return { model, math, step: integer('step'), layer: integer('layer'), op: q.get('op'),
    level: q.get('level'), field: q.get('field'), compare:q.get('compare'),
    ...(q.has('book')?{book:q.get('book'),at:integer('at')+1}:{}),
    ...(q.get('qkv')==='fused'?{fused:true}:{}),
    ...(['host','cuda'].includes(q.get('timing'))?{timing:q.get('timing')}:{}),
    ...(q.get('level')==='source'?{line:q.get('line'),variant:q.get('variant')}:{}) };
}
