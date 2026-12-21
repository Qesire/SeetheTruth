// A stack record has its own feature space and lifetime. Its neighbours are
// the actual producers and readers, not the previous/next clock ticks.
const sequence = {
  vision: [1152, '图像行', '每个视觉位置有自己的行，16 个头读取视觉序列。注意力和前馈各更新一次残差，后续合并才改变行数。'],
  language: [5120, '图文行', '当前行只读取允许的前缀。64 个查询头共享 8 组键和值，输出仍落在原来的图文位置。'],
  refine: [5376, '条件行', '上下文内部做全注意力和逐行前馈，保留原行序。此时联合主干尚未读取音频或目标视频。'],
  decoder: [2048, '解码行', '一次解码调用包含体素行和 5 个附加行。非因果注意力可以在这个块内混合，输出投影再取回体素位置。'],
  t5: [4096, '文字行', '每个有效位置都可以读取双向文字上下文。64 个头各有 64 维，按相对距离查偏置，注意力和前馈各写回一次。'],
};

function space(n) {
  const { stack, row } = n.unit;
  if (sequence[stack] && (stack !== 't5' || row.kind === 't5_block')) {
    const [d, axis, geometry] = sequence[stack];
    return { formula:'X ↦ X + Δ(X)　n × ' + d, geometry, axis, dims:[d,d], map:'行号保留' };
  }
  const [a,b] = row.channels;
  const dims = [a ?? 'ID',b];
  if (stack === 'amp') return {
    formula: 'T × ' + a + ' → ' + row.rate + 'T × ' + b,
    geometry: '每个声道沿自己的时间轴上采样。三条卷积支路取平均，保持这一级的新时间长度。',
    axis:'声道时间', dims, map:'时间 × ' + row.rate, step:row.rate,
  };
  if (stack === 't5') return {
    formula: row.kind === 'embedding' ? 'token ID → ℝ⁴⁰⁹⁶' : row.kind === 'slice' ? 'N × 4096 → L × 4096' : 'ℝ⁴⁰⁹⁶ → ℝ⁴⁰⁹⁶',
    geometry: row.operation, axis:'文字行', dims, map:row.kind === 'slice'?'取有效行':'行号保留',
  };
  const down = row.strides || row.kind === 'resample' && stack === 'vae';
  const up = row.kind === 'resample' && stack === 'decode';
  const axis = '时空网格';
  const map = down ? '降采样' : up ? '上采样' : row.kind === 'spatial_attention' ? '帧内读取' : '网格保留';
  const step = down ? -2 : up ? 2 : 1;
  const formula = 'C × T × H × W　' + dims[0] + ' → ' + b + ' 通道';
  const geometry = row.strides ? '时间步幅 ' + row.strides[0] + '，高度和宽度步幅 ' + row.strides[1] + '。' + row.operation
    : row.operation;
  return { formula, geometry, axis, dims, map, step };
}
export function describeUnit(tree, n, point) {
  const { stack, row, index } = n.unit;
  const spaceInfo = space(n);
  const stackName = tree.records.get(stack).label;
  const numbered = ['vision','language','refine','decoder','amp'].includes(stack) || row.kind === 't5_block';
  const title = numbered ? n.label : stackName + ' · ' + (index+1);
  const previous = n.reads.map(id => tree.records.get(id)).filter(op => !op.jump);
  const consumers = tree.leaves.filter(op => !op.jump && op.reads.includes(n.id));
  const last = tree.spec.calls - 1, top = tree.spec.layers - 1;
  const spot = (op, name) => op.zone === 'decode' ? point(op.id,name,last,top) : point(op.id,name);
  const stops = previous.map(op => spot(op, '来自' + op.label));
  if (n.id === 'decode0') {
    stops.length = 0;
    stops.push(point('nextV','末次视频写回',last,top));
  }
  stops.push(spot(n, '本级输出'));
  for (const op of consumers) stops.push(spot(op,'交给' + op.label));
  stops.sort((a,b) => a.index-b.index);
  let life = row.output;
  if (n.id === 'lang49') life = '这一份输出有两个去向。第 51 层继续计算，条件端口在整栈运行完后读取保存的第 50 层输出。';
  else if (stack === 'language' && index > 49) life += ' 已保存的条件不受这里的写回影响。';
  else if (stack === 'vision' && consumers.length > 1) life += ' 同一份输出还经过单独的合并投影，写入图文支路。';
  else if (stack === 'refine') life += ' 下次预测从保存的图文条件重新计算。';
  else if (stack === 'decoder') life += ' 下一块图像会重新建立自己的行。';
  return { title, ...spaceInfo, life, stops, parameter:row.path, stackName, op:n.id };
}
