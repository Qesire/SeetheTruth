const node = (id, kind, x, y, params = {}) => ({ id, kind, x, y, params });
const parameter = (id, values, x, y) => {
  const zeros = values.map(row => row.map(() => 0));
  return node(id, 'parameter', x, y, { values, optimizer: { t: 0, m: zeros, v: zeros } });
};
const edge = (from, to, port = 'x') => ({ from, to, port });
const graph = (title, nodes, edges) => ({ schema: 'seethetruth-learning-lab-v1', title, nodes, edges });
const format = value => Number(value.toPrecision(7)).toString();
const length = values => Math.hypot(...values.flat());
const valueOf = (record, id) => record.session.trace.steps.find(step => step.id === id).values;
const rootHalf = Math.SQRT1_2;

function probabilityGraph(title, operator, shift) {
  // Affine projection materializes large logits without exceeding source parameter bounds.
  const offset = shift / 100;
  return graph(title, [
    parameter('source', [[0, 1, -2, 100]], 30, 25),
    parameter('projection', [[1, 0, 0], [0, 1, 0], [0, 0, 1], [offset, offset, offset]], 30, 275),
    node('logits', 'matmul', 310, 120),
    node('lse', 'row_logsumexp', 580, 40),
    node('prob', operator, 580, 250),
  ], [edge('source', 'logits', 'a'), edge('projection', 'logits', 'b'),
    edge('logits', 'lse'), edge('logits', 'prob')]);
}

export const conceptExperiments = {
  'concept:wan-layernorm': {
    operators: ['add', 'layernorm'],
    courses: ['building'],
    label: '动态幅度 a',
    options: [2, 1, 0, -1],
    prompt: '把 a = 1 的基准行与所选行放在同一张图里。两行分别归一化，ε = 10⁻⁶。',
    make: a => graph('固定条件与逐行归一化', [
      parameter('dynamic', [[1, -1, 0, 0], [a, -a, 0, 0]], 30, 25),
      parameter('condition', [[0, 1, -1, 0], [0, 1, -1, 0]], 30, 270),
      node('residual', 'add', 310, 130),
      node('normalized', 'layernorm', 580, 130, { epsilon: 1e-6 }),
    ], [
      edge('dynamic', 'residual', 'a'), edge('condition', 'residual', 'b'), edge('residual', 'normalized'),
    ]),
    metrics: record => {
      const [base, changed] = valueOf(record, 'normalized');
      const rows = valueOf(record, 'residual');
      return [
        ['相加后的两行', rows.map(row => '[' + row.join(', ') + ']').join(' → ')],
        ['归一化前 · 第三通道', rows.map(row => format(row[2])).join(' → ')],
        ['归一化后 · 第三通道', [base, changed].map(row => format(row[2])).join(' → ')],
      ];
    },
  },
  'concept:log-sum-exp': {
    operators: ['row_logsumexp', 'log_softmax', 'matmul'],
    courses: ['building', 'papers'],
    label: '分数整体偏移',
    options: [0, 1000, -1000],
    prompt: '给整行分数加上同一个数。观察 LSE 变动后从分数中扣除它的结果。',
    make: shift => probabilityGraph('稳定的逐行 Log-Sum-Exp', 'log_softmax', shift),
    metrics: record => [
      ['归一化常数', format(valueOf(record, 'lse')[0][0])],
      ['LogSoftmax', valueOf(record, 'prob')[0].map(format).join('，')],
    ],
  },
  'concept:softmax': {
    operators: ['softmax', 'row_logsumexp', 'matmul'],
    courses: ['building'],
    label: '分数整体偏移',
    options: [0, 1000, -1000],
    prompt: '改变分数的共同偏移量，检查分数差不变时概率会不会改变。',
    make: shift => probabilityGraph('稳定的逐行 Softmax', 'softmax', shift),
    metrics: record => [
      ['Softmax 概率', valueOf(record, 'prob')[0].map(format).join('，')],
      ['LSE', format(valueOf(record, 'lse')[0][0])],
    ],
  },
  'concept:rope': {
    operators: ['rope2d', 'transpose2d', 'matmul'],
    courses: ['building', 'cache'],
    label: '位置偏移',
    options: [0, 1, 4],
    prompt: '把两个相邻位置一起后移，看看坐标改动后内积是否相同。',
    make: offset => graph('RoPE 共同平移保持内积', [
      parameter('source', [[3, 4], [3, 4]], 40, 120),
      node('rotation', 'rope2d', 310, 120, { offset }),
      node('transpose', 'transpose2d', 580, 275),
      node('dotProducts', 'matmul', 850, 120),
    ], [
      edge('source', 'rotation'), edge('rotation', 'transpose'),
      edge('rotation', 'dotProducts', 'a'), edge('transpose', 'dotProducts', 'b'),
    ]),
    metrics: record => {
      const [first, second] = valueOf(record, 'rotation');
      const products = valueOf(record, 'dotProducts');
      return [
        ['第一根指针', first.map(format).join('，')],
        ['第二根指针', second.map(format).join('，')],
        ['平方范数', [products[0][0], products[1][1]].map(format).join('，')],
        ['两根指针内积', format(products[0][1])],
      ];
    },
  },
  'concept:svd': {
    operators: ['matmul'],
    courses: ['papers'],
    label: '保留项数',
    options: [1, 2],
    prompt: '只保留第一条半轴时，查重构误差是否等于第二个奇异值。',
    make: rank => graph('用给定奇异向量做 SVD 截断重构', [
      parameter('u', [[rootHalf, -rootHalf], [rootHalf, rootHalf]], 30, 30),
      parameter('sigma', [[5, 0], [0, rank === 2 ? 2 : 0]], 30, 265),
      parameter('vT', [[1, 0], [0, 1]], 310, 270),
      node('us', 'matmul', 310, 30),
      node('out', 'matmul', 580, 140),
    ], [edge('u', 'us', 'a'), edge('sigma', 'us', 'b'), edge('us', 'out', 'a'), edge('vT', 'out', 'b')]),
    metrics: record => {
      const out = valueOf(record, 'out');
      const target = [[5 * rootHalf, -2 * rootHalf], [5 * rootHalf, 2 * rootHalf]];
      const error = length(out.map((row, i) => row.map((value, j) => value - target[i][j])));
      return [
        ['重构矩阵', out.map(row => '[' + row.map(format).join('，') + ']').join('，')],
        ['Frobenius 误差', format(error)],
      ];
    },
  },
};

export function runConcept(core, id, input) {
  const experiment = conceptExperiments[id];
  if (!experiment?.options.includes(input)) throw Error('未知实验参数');
  const record = core.inspectGraph(experiment.make(input), { numeric: true, id: 'portal_' + id.split(':')[1] });
  if (!record.numericOk || record.evidence !== 'SYNTHETIC_NUMERIC') throw Error('未取得原生数值执行');
  return { record, metrics: experiment.metrics(record) };
}
