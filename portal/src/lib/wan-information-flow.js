import { requiredNodes } from './functional-timeline.js';

// FFNDS@d35f764, research/learning_tree/02_FLOW_MATCHING_AND_SAMPLING.md.
// This frozen D4 schedule uses native FP32 sigma values, with no explicit CFG.
const knots = [1, .9375, .8333333134651184, .625, 0];
export const steps = knots.slice(0, -1).map((sigma, k) => ({
  k, sigma, next: knots[k + 1], h: sigma - knots[k + 1], expert: k < 2 ? 'H' : 'L',
}));

export const targets = [
  { id: 'fixed', name: '图像投影 c', site: 'G03', branch: 'R01', anchor: 'conditions',
    note: '这是把图像、掩码和偏置单独写出的代数项。原生卷积可以一次投影全部通道。' },
  { id: 'patch', name: '块投影 r', site: 'G03', branch: 'R04', anchor: 'width',
    note: '同一专家内，固定项在相邻差分中抵消。若切换专家，还要加上权重变化产生的差。' },
  { id: 'norm', name: 'LayerNorm', site: 'G12', branch: 'R04', anchor: 'denominator',
    note: '每个位置独立归一化。当前行的通道共用一个分母，所以固定输入分量的归一化值也会变。' },
  { id: 'ada', name: 'AdaLN', site: 'G13', branch: 'R03c', anchor: 'modulation',
    note: '时间给出逐通道缩放与偏移。缩放要乘当前的归一化结果，提前知道时间表只解决了一部分计算。' },
  { id: 'qkv', name: '自注意力 QKV', site: 'G14', branch: 'R10', anchor: 'width',
    note: '这里只取首层线性投影，止于 Q/K 归一化和旋转之前。当前调用的文本分支在后面的交叉注意力汇入。' },
  { id: 'kv', name: '文本 K/V', site: 'G16', branch: 'R02', anchor: 'conditions',
    note: '同一层、专家、文本和数值实现下可复用文本键值。交叉注意力的查询仍来自当前视频。' },
  { id: 'flow', name: '整网速度 v', site: 'G07', branch: 'R07', anchor: 'loop',
    note: '合并显示首层注意力之后的计算。文本通过交叉注意力写进残差，最终输出头读出本步速度。' },
  { id: 'write', name: '采样写回', site: 'G08', branch: 'R08', anchor: 'loop',
    note: '更新读取旧状态、当前速度和步长。下一轮才读取新状态，最后一次写回交给 VAE 解码。' },
];

// Condensed functional DAG. The same request roots persist through all calls.
// We hold the grid, implementation, precision and expert schedule fixed.
const graph = new Map();
function put(id, name, ...reads) {
  graph.set(id, { id, name, reads });
}
put('image', '首帧编码与掩码');
put('text', '文本编码');
put('x0', '初始噪声');
for (const expert of ['H', 'L']) put(expert, expert + ' 专家参数');
for (const { k, expert } of steps) {
  put('clock' + k, '第 ' + k + ' 步时间表');
  put('fixed' + k, '图像投影 c', 'image', expert);
  put('patch' + k, '块投影 r', 'x' + k, 'fixed' + k, expert);
  put('norm' + k, '归一化行 n', 'patch' + k);
  put('time' + k, '时间调制参数', 'clock' + k, expert);
  put('ada' + k, '调制行 u', 'norm' + k, 'time' + k);
  put('qkv' + k, '首层 QKV', 'ada' + k, expert);
  put('context' + k, '投影后的文本', 'text', expert);
  put('kv' + k, '首层文本 K/V', 'context' + k, expert);
  put('rest' + k, '余下计算（含交叉注意力）', 'qkv' + k, 'patch' + k,
    'time' + k, 'kv' + k, 'context' + k, expert);
  put('flow' + k, '速度 v' + k, 'rest' + k, 'clock' + k, expert);
  put('write' + k, '第 ' + k + ' 步写回', 'x' + k, 'flow' + k, 'clock' + k);
  put('x' + (k + 1), '状态 x' + (k + 1), 'write' + k);
}

const sourceIds = k => ['x' + k, 'image', 'text', 'clock' + k];

export function traceStep(k) {
  if (!Number.isInteger(k) || !steps[k]) throw new RangeError('Unknown D4 step');
  const boundary = 'x' + k;
  const local = new Map(graph);
  local.set(boundary, { ...graph.get(boundary), reads: [] });
  const roots = sourceIds(k);
  return targets.map(target => {
    const id = target.id + k;
    const here = requiredNodes([id], local);
    const full = requiredNodes([id], graph);
    const reach = roots.map(root => here.has(root) ? 'here' : full.has(root) ? 'history' : 'none');
    const reads = graph.get(id).reads.map(parent => graph.get(parent).name);
    return { ...target, reach, reads };
  });
}

// Count only dense SA, CA and FFN matrix products. A retained fraction is an
// idealized cost scenario, independent of the native graph experiment.
export const shape = { N: 21 * 29 * 52, d: 5120, m: 13824, L: 512, layers: 40 };
const { N, d, m, L, layers } = shape;
export const terms = [
  { label: '视频两两交互', mac: layers * 2 * N * N * d, degree: 2 },
  { label: '随行数变化', mac: layers * (6 * N * d * d + 2 * N * d * m + 2 * N * L * d), degree: 1 },
  { label: '文本 K/V', mac: layers * 2 * L * d * d, degree: 0 },
];
export const onePass = terms.reduce((total, term) => total + term.mac, 0);
export const firstQkvShare = 3 * N * d * d / onePass;

export function tokenBudget(rho, covered) {
  if (!Number.isFinite(rho) || rho <= 0 || rho > 1 ||
      !Number.isInteger(covered) || covered < 0 || covered > steps.length) {
    throw new RangeError('Invalid token fraction or step count');
  }
  const baseline = steps.length * onePass;
  const remaining = terms.map(({ mac, degree }) =>
    mac * (steps.length - covered + covered * rho ** degree));
  const total = remaining.reduce((sum, value) => sum + value, 0);
  return { baseline, remaining, total, saved: (baseline - total) / baseline };
}

export const origins = ['状态', '首帧', '文本', '时间'];
export const legend = {
  here: ['●', '本步路径'], history: ['↶', '仅经此前写回'], none: ['·', '无路径'],
};

// One shortest witness on the same graph used for the matrix. Keeping x_k
// as a named vertex makes the call boundary visible even across an expert swap.
export function witness(k, target, column) {
  if (!Number.isInteger(k) || !steps[k] || !targets.some(row => row.id === target) ||
      !Number.isInteger(column) || !origins[column]) throw new RangeError('Invalid trace selection');
  const root = sourceIds(k)[column];
  const paths = [[target + k]];
  const seen = new Set();
  for (const path of paths) {
    const current = path[0];
    if (current === root) return path.map(id => ({ id, name: graph.get(id).name }));
    if (seen.has(current)) continue;
    seen.add(current);
    for (const parent of graph.get(current).reads) paths.push([parent, ...path]);
  }
  return [];
}
