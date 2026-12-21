import { timeSpans } from './atlas-time.js';
import { describeUnit } from './atlas-stack.js';

// Enclosures are sets of *operations*, not extra edges. The cut of the
// induced subgraph is retained at leaf resolution, even for folded modules.
// A modality follows its own row/port. Influence on a different row is
// indicated at a mixing operation, not by relabelling the recipient.
export const inks = {
  layer: { name: '层', color: '#29629a', tint: '#e3eef9', dash: '' },
  module: { name: '模块', color: '#8e4b10', tint: '#f7ebd8', dash: '9 3' },
  video: { name: '视频', color: '#086950', tint: '#daf0e7', dash: '' },
  audio: { name: '音频', color: '#7948aa', tint: '#ede4f8', dash: '5 3' },
  text: { name: '文字', color: '#a73d70', tint: '#f8e4ee', dash: '2 3' },
  reference: { name: '给定画面', color: '#0d6179', tint: '#daedf3', dash: '10 3 2 3' },
};
export const comparisonInk = { color:'#b33e30', tint:'#fae4df', dash:'11 3 2 3', secondary:true };

// Each reported transfer crosses at least one of the two cuts. In the
// nested case, this retains both entry into and exit from the inner module.
export function compareClosures(tree, a, b) {
  const joint = [...a.members].filter(id=>b.members.has(id));
  const forward = [], reverse = [];
  for (const node of tree.leaves) for (const id of node.reads) {
    const ab = a.members.has(id) && b.members.has(node.id);
    const ba = b.members.has(id) && a.members.has(node.id);
    if (ab !== ba) (ab ? forward : reverse).push([id,node.id]);
  }
  return { joint, forward, reverse };
}

export function cutOf(tree, members) {
  const input = [], output = [], inside = [];
  for (const node of tree.leaves) for (const id of node.reads) {
    const a = members.has(id), b = members.has(node.id);
    if (a && b) inside.push([id, node.id]);
    else if (b) input.push([id, node.id]);
    else if (a) output.push([id, node.id]);
  }
  return { input, output, inside, spans: timeSpans(tree, [...members]) };
}

export function closureAtlas(tree) {
  const { model, step: k, layer: l, spec, clock, records, leaves } = tree;
  const wan = model === 'wan';
  const w = spec.hidden, heads = spec.heads;
  const last = spec.calls - 1, top = spec.layers - 1;
  const items = new Map();
  const block = n => n.zone === 'block' && !n.jump;
  const has = (n, ...names) => names.some(name => n.id === name || n.parents.includes(name));
  const ids = (...names) => n => has(n, ...names);
  const point = (id, label, step = k, layer = l) => {
    const index = clock.indexOf(id, step, layer);
    if (index < 0) throw Error('生命周期缺少落点 ' + id);
    return { id, label, step, layer, index };
  };
  const nextCall = (id, label) => k < last ? point(id, label, k+1, 0) : null;
  const nextLayer = l < top ? point('residual', '下一层接收', k, l+1) : point('final', '末层交给输出头', k, top);
  const previousLayer = l ? point('afterFFN', '上一层写回', k, l-1) : point('patch', '本轮入口', k, 0);
  const rowSpace = 'N × ' + w;
  const modules = [], roles = [];
  function add(axis, key, title, formula, geometry, life, include, points, figure, extra = {}) {
    const members = new Set(leaves.filter(include).map(n => n.id));
    if (!members.size || items.has(key)) throw Error('闭包范围不明确 ' + key);
    const ink = axis === 'role' ? key : axis;
    const stops = points.filter(Boolean);
    for (let i = 1; i < stops.length; i++) if (stops[i-1].index >= stops[i].index)
      throw Error('生命周期顺序错误 ' + key + '.' + stops[i].id);
    const partialRanges = [...members].filter(id => records.get(id).jump);
    const item = { key, axis, title, ...inks[ink], formula, geometry, life, members, partialRanges, points: stops, figure, ...extra };
    if (axis === 'role') roles.push(item);
    if (axis === 'module') modules.push(item);
    items.set(key, item);
    return item;
  }

  // Each layer has its own parameters, but keeps the row addresses fixed.
  const owner = add('layer', 'main', '主干第 ' + (l+1) + ' 层', 'X[' + l + '] → X[' + (l+1) + ']　' + rowSpace,
    '每行是 ' + w + ' 维向量。' + (wan ? '视频行保留时间和二维分块坐标，文字键值在旁路。'
      : '行空间由图文、关键帧、双声道和目标视频组成。行号、原坐标与模态标签逐层保留。'),
    '预测 ' + (k+1) + ' 中，入口残差在注意力写回时仍可读取。前馈结束后，新残差' +
      (l < top ? '交给第 ' + (l+2) + ' 层，那里用新的参数重算 Q、K、V。' : '交给本次输出头。下一轮从更新的潜变量重建序列。'),
    block, [previousLayer, point('residual', '进入本层'), point('afterSelf', '注意力写回'),
      wan && point('afterCross', '文字写回'), point('afterFFN', '本层出口'), nextLayer], 'layer',
    { parameter: tree.floor.parameterScope });

  function module(key, title, formula, geometry, life, include, points, figure, extra) {
    return add('module', key, title, formula, geometry, life, include, points, figure, extra);
  }
  module('embedding', wan ? '文字编码' : '图文编码', wan ? '24 层 · 每行 4096 维' : 'h[50] → C　宽 5120',
    wan ? '文字行双向互读，分桶相对偏置保留词序。有效行由编码器交给文字映射。'
      : '视觉行在相邻 2 × 2 区域合并后填入序列，图文主干使用因果读取。第 49 号块保存中间态。',
    wan ? '每次请求准备一次。预测开始时补齐并交给当前专家。'
      : '第 50 层后的张量跨越后续 14 层保留。完整编码结束后取出该值，每次预测重新精炼。',
    wan ? ids('prompt','tokenize','t5Lengths','t5') : ids('prompt','prepareText','qwenInputs','wordRows','visionPatch','visionMap','vision','merge','language','condition','textTags'),
    wan ? [point('prompt','文字'), point('t526','编码完成'), point('padText','本轮补齐'), point('text','专家映射')]
      : [point('lang49','保存中间态'), point('finalText','全栈结束'), point('condition','取出条件'), point('refined','本轮精炼')], 'sequence');
  module('referenceEncoder', wan ? '首帧编码' : '关键帧编码', wan ? 'RGB → 16 通道 + 4 通道掩码' : 'RGB → 24 × 1 × 2 × 2',
    wan ? '首帧与补零帧组成视频，用因果卷积压缩。已知位置的掩码沿时间轴重排。'
      : '压缩后的潜网格仍有时间、高度和宽度坐标。四个相邻体素组成 96 维视觉行。',
    wan ? '条件与掩码在请求内固定，和每轮新的潜视频按通道拼接。' : '关键帧的轻噪声只抽取一次，每轮投影同一份参考潜变量。',
    wan ? ids('image','pad','vae','mask','conditioning') : ids('image','framePixels','vaeStats','vae','refNoise','reference'),
    wan ? [point('image','给定首帧'), point('mask','有效位'), point('concat','本轮拼接')]
      : [point('image','给定画面'), point('refNoise','一次加噪'), point('reference','条件分块'), point('video','本轮投影')], 'grid');
  module('pack', '输入装配', wan ? '36 × 1 × 2 × 2 → 5120' : '96, 32, 5120 → 5376',
    wan ? '16 通道当前视频、4 通道掩码和 16 通道首帧条件沿通道相接。一次卷积将一个局部块变为一行。'
      : '媒体先映射到相同特征宽度，图文经过两层精炼。按原行号合并，音频和画面仍使用各自的坐标。',
    '每次预测重新装配。第一层接收整张表，后续层沿原行地址更新内容。',
    n => has(n,'canvas','layout','position','initial','entry','noise') && !has(n,'adaIndex','clock','time','mod','padText','textUp','text'),
    wan ? [point('noise','请求初值'), point('concat','本步装配'), point('patchConv','分块投影'),point('patch','补齐视频行'),point('residual','第一层',k,0)]
      : [point('video','视频映射'), point('audio','音频映射'), point('patch','合并'), point('residual','第一层',k,0)], 'grid');
  module('conditionMap', wan ? '专家文字映射' : '条件精炼', wan ? '4096 → 5120 → 5120' : '5120 → 5376 → F₂(F₁(C′))',
    wan ? '逐行投影，中间使用 GELU。模型端口把文字补到 512 行。' : '两层精炼块各自包含自注意力和 SwiGLU。末端 RMSNorm 保持行宽。',
    wan ? '同一份映射供本轮多层读取，各层分别生成文本键值。专家切换时重新计算。' : '每轮从图文条件开始精炼，主干新写入的图文行不会倒流回原始条件。',
    wan ? ids('padText','textUp','text') : ids('embed','refine','refined'),
    wan ? [point('padText','补齐'),point('text','专家投影'),point('crossk','本层文字键')]
      : [point('embed','投影'),point('refine1','第二层'),point('refined','归一化'),point('patch','装配')], 'sequence');
  module('modulation', '时间调制', wan ? 'e(t) + bₗ → 6 × 5120' : '索引 3i + m → 6 × 5376',
    wan ? '时间向量广播到视频行。注意力与前馈分别使用平移、缩放和门。'
      : '本层按噪声时间索引 i 和模态标签 m 选出六组向量。输出头另按时间索引取值。',
    '时间嵌入跨本轮各层复用。本层的门在对应写回处消费，下一层重新生成自己的调制量。',
    ids('clock','time','mod','adaIndex','params','conditioned','gate','affine','ffgate'),
    [point('clock','本轮时钟'),point('mod','准备调制'),point('params','本层选择'),point('gate','注意力门'),point('ffgate','前馈门')], 'modulation');
  module('attention', wan ? '视频自注意力' : '联合注意力', 'P = softmax(QKᵀ / √128)　O = PV',
    (wan ? '每个头保留 N 个查询，只取 M 个有效键和值，M ≤ N。' : '每个头的查询与键形成 N × N 关系。图文、参考画面、声音和视频共同参与分母。')+'每个非空查询的概率落在键轴的单纯形上。',
    '本层从同一版残差生成 Q、K、V。读取结果经过合头投影和门控写回，临时权重到这次读取结束为止。',
    ids('attention'), [point('norm','分支入口'), point('prob','键轴分母'), point('context','读值'),
      point('afterSelf','写回'), point(wan ? 'ln3' : 'norm2',wan ? '交叉查询' : '前馈读取')], 'matrix',
    { experiment: wan ? 'rope' : 'prune' });
  module('qkv', '查询、键和值', w + ' → ' + heads + ' × 128',
    wan ? 'Q 和 K 在 5120 维上归一化，再拆头。三轴旋转保留各旋转平面内的长度。'
      : '拆成 56 个头后各自沿 128 维归一化。三轴位置旋转占每头 96 维，余下 32 维通过。',
    'Q、K 进入点积。V 绕过分数和归一化，到加权求和处才与概率汇合。',
    ids('q','k','v','qnorm','knorm','qheads','kheads','vheads','qrope','krope'),
    [point('conditioned','共同输入'),point('q','查询'),point('v','值旁路'),point('scores','点积'),point('context','汇合')], 'projection');
  if (wan) module('cross', '文字交叉注意力', 'Qᵥ Kₜᵀ → N × 512　O = P Vₜ',
    '纵轴是视频查询，横轴是补齐并映射的文字行。矩阵允许视频读取文字，输出仍落在视频地址上。',
    '自注意力先写回。新视频状态产生查询，读取这一层的文本键值。结果直接相加，文字条件保持原值。',
    ids('cross'), [point('afterSelf','接收视频'),point('crossk','文字键'),point('crossprob','文字分母'),point('afterCross','直接写回'),point('norm2','进入前馈')], 'matrix',
    { experiment: 'text' });
  module('ffn', '逐行前馈', w + ' → ' + spec.ffnWidth + ' → ' + w,
    '对行序独立作用，雅可比按行分块。' + (wan ? '上投影后逐元素使用 GELU。' : 'SwiGLU 在中间宽度内相乘。') + '下投影回到残差空间。',
    '旧残差绕过前馈。分支更新经写回门加到该残差，新状态交给下一层或输出头。',
    ids('write'), [point('norm2','入口'), point('up','扩维'), point('down','降维'),point('ffgate','写回门'),point('afterFFN','新残差'),nextLayer], 'projection',
    { experiment: wan ? 'ffn' : null });
  module('head', '速度读出', wan ? '5120 → 64 → 16 × 1 × 2 × 2' : '5376 → 96, 32',
    wan ? '每行还原为四个 16 通道体素。' : '两个头均计算整张表，再按模态索引选行。视频还要剔除条件行。',
    '末层归一化及时间调制之后产生速度。采样器把它与旧的潜状态合成新的目标。',
    ids('head','targetV'), [point('afterFFN','末层出口',k,top),point('final','头部归一化'),point('vhead','视频速度'),
      !wan && point('targetV','排除条件'),point('nextV','更新状态')], 'projection');
  module('sampler', '状态更新', wan ? 'x′ = x − (σ − σ′)v' : 'x′ₘ = xₘ + Δtₘ vₘ',
    wan ? '每个潜变量分量沿速度方向前进，四段步长由五个网格点确定。' : '音频与视频在两个不同的时间网格上推进。每条轨道的 50 个端点对应 49 次预测。',
    '只写目标潜变量。' + (k === last ? '最后一次更新后直接解码。' : '下一轮从新状态和请求的原始条件重建输入。'),
    n => has(n,'grid','nextV','nextA') || n.jump?.unit === 'step',
    [point('grid','建立网格'), point('nextV','视频更新'), !wan && point('nextA','音频更新'),
      nextCall(wan ? 'concat' : 'video','下一轮读取') || point(wan ? 'decode0' : 'unpack','转到解码',last,top)], 'steps');
  module('visualDecoder', '画面解码', wan ? '16 通道 → RGB' : '24 → 2048 → 3072',
    wan ? '每个时间平面内的空间注意力可以混合远处位置，因果卷积沿时间向后传播。'
      : '分块还原后，每个潜体素进入 36 层解码主干。像素块形状为 4 × 16 × 16 × 3。',
    '只在最后一次更新后解码。' + (wan ? '缓存保留过去卷积特征，直到完成这一段视频。' : '分段和空间重叠拼接决定单次调用能混合的范围。'),
    ids('decode','rgb'), [point('nextV','末次更新',last,top),point(wan ? 'decode0' : 'unpack','还原',last,top),point('rgb','画面',last,top)], 'grid');
  if (!wan) module('audioDecoder', '声道解码', '40 Hz × 800 = 32 kHz',
    '左右声道当作两个样本，各用相同单声道权重。七级上采样之积为 5 × 5 × 2⁵。',
    '最后一次音频更新后分开两路，波形生成完成后再合成立体声。这里没有声道间的注意力读取。',
    ids('sound','stereo','sampleRate'), [point('nextA','末次更新',last,top),point('mono','分声道',last,top),point('amp6','末级上采样',last,top),point('stereo','立体声',last,top),point('sampleRate','采样率',last,top)], 'sound');

  const shared = n => block(n) || n.jump || has(n, 'position','poswave','adaIndex','freqs','patchConv','patchRows','validLength','patch','final','scale','vhead','ahead');
  const video = add('role', 'video', '目标视频', wan ? 'xᵥ ∈ ℝ^(16 × T × H × W)' : '一行 = 24 × 1 × 2 × 2',
    '潜网格按时间、高度、宽度定位。1 × 2 × 2 分块保留原地址。' + (wan ? '首帧条件沿通道并入。' : '目标行与参考行共用投影，采样时只写目标。'),
    '从目标噪声开始。层间传递隐藏行，轮间只接续更新的潜视频。' +
      (wan ? '文字可改变视频，视频不会反写文字。' : '联合读取可受到音频的影响，视频更新仍交给视频入口。'),
    n => (shared(n) && !has(n,'crossk','crossv')) || has(n,'vnoise','vrows','noise','video','concat','vout','targetV','nextV','decode','rgb','delivery'),
    [point(wan ? 'noise' : 'vnoise','视频初值'),point(wan ? 'concat' : 'video','本轮输入'),point('context','读取'),
      point('nextV','视频写回'),nextCall(wan ? 'concat' : 'video','下一轮视频'), point('rgb','末步后成片',last,top),!wan && point('delivery','交付',last,top)], 'grid');
  if (!wan) add('role', 'audio', '目标音频', '2 × Tₐ × 32　每声道 40 行 / 秒',
    '左右声道各自沿时间展开。同一时刻可以共享时间坐标，内存中的声道接缝不对应时间相邻。',
    '声音从独立噪声开始。联合注意力允许声音与视频互读。只把音频速度写入本路的潜变量，末步后按声道解码。',
    n => shared(n) || has(n,'anoise','arows','noise','audio','aout','nextA','sound','stereo','sampleRate','delivery'),
    [point('anoise','声音初值'),point('audio','音频映射'),point('context','联合读取'),point('nextA','音频写回'),
      nextCall('audio','下一轮音频'),point('stereo','末步后波形',last,top),point('sampleRate','采样率',last,top),point('delivery','交付',last,top)], 'sound', { experiment: 'prune' });
  add('role', 'text', wan ? '文字条件' : '图文条件', wan ? 'L × 4096 → 512 × 5120' : 'N(C) × 5120 → N(C) × 5376',
    wan ? '沿文字位置排列，视频只从本层文字键值中读取。' : '上下文由图文行组成。来源和模态标签分开保存，图像行可带视觉标签。',
    wan ? '编码跨预测保留。每次交叉读取在值汇合时将信息送往视频，原文字不参与视频写回。'
      : '图文隐藏行在层内更新，到读出后结束。下一轮复用原中间态，不接续上一轮末层的图文行。',
    wan ? n => n.jump || has(n,'prompt','tokenize','t5Lengths','t5','padText','textUp','text','crossk','crossv','crossscores','crossscaled','crossprob','crosscontext')
      : n => shared(n) || has(n,'prompt','image','prepareText','qwenInputs','wordRows','visionPatch','visionMap','vision','merge','language','condition','textTags','embed','refine','refined'),
    wan ? [point('t526','有效文字行'),point('text','本轮映射'),point('crossk','键'),point('crosscontext','传入视频'),nextCall('padText','再读原条件')]
      : [point('condition','保存条件'),point('refined','精炼'),point('context','联合读取'),point('final','末层读出'),nextCall('embed','再读原条件')], 'sequence',
    { experiment: wan ? 'text' : null });
  add('role', 'reference', wan ? '给定首帧' : '关键帧条件', wan ? '16 通道 + 掩码 4 通道' : '参考块 ∈ ℝ⁹⁶',
    wan ? '首帧潜变量与掩码对齐到目标网格。并入卷积后，主干中没有独立首帧条件序列。'
      : '关键帧和目标视频拥有各自的行范围与原坐标。这里跟踪的是视觉潜条件，图文编码另有一条读取照片的支路。',
    wan ? '请求内固定，进入每次输入卷积后融入视频特征。' : '每次预测重新读取加噪一次的条件。视觉头计算其速度，采样器将其排除。',
    wan ? n => n.jump?.unit === 'step' || has(n,'image','pad','vae','mask','conditioning','concat','patchConv','patchRows','patch')
      : n => shared(n) || has(n,'image','framePixels','vaeStats','vae','refNoise','reference','video','vout','targetV'),
    wan ? [point('image','首帧'),point('mask','位置掩码'),point('concat','本轮拼接'),point('patch','并入视频'),nextCall('concat','再读首帧')]
      : [point('refNoise','加噪一次'),point('video','与目标同投影'),point('context','联合读取'),point('targetV','排除条件'),nextCall('video','再读条件')], 'grid');

  // Build a boundary for a secondary layer on demand. The 64-layer text
  // stack, for example, must not cost 64 contours on every redraw.
  function lookup(key) {
    if (items.has(key)) return items.get(key);
    if (!key?.startsWith('unit-')) return;
    const n = records.get(key.slice(5));
    if (!n?.unit) return;
    const unit = describeUnit(tree,n,point);
    return add('layer',key,unit.title,unit.formula,unit.geometry,unit.life,ids(n.id),unit.stops,'unit',
      { unit, parameter:n.path });
  }
  function layerAt(operation) {
    return operation.unit ? lookup('unit-'+operation.id) : owner;
  }
  function defaultModule(operation) {
    const n = operation.group ? records.get(operation.children[0]) : operation;
    if (n.jump?.unit === 'layer' || n.id === 'residual') return items.get('attention');
    if (has(n,'write')) return items.get('ffn');
    if (has(n,'attention')) return items.get('attention');
    if (has(n,'cross')) return items.get('cross');
    if (has(n,'embed','refine','refined')) return items.get('conditionMap');
    return modules.find(m => m.members.has(n.id)) || items.get('pack');
  }
  const detailed = new Map();
  function describe(item) {
    if (!detailed.has(item.key)) detailed.set(item.key, { ...item, ...cutOf(tree, item.members) });
    return detailed.get(item.key);
  }
  return { items, owner, modules, roles, video, defaultModule, describe, lookup, layerAt };
}
