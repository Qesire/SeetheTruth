import { projectReadings } from './atlas-execution.js';
import { mathById } from './atlas-math.js';

// Each occurrence is a contiguous computation or a set of independent
// branches with the same local rule. Separate applications of a rule keep
// distinct ids. Never fuse two distant normalizations through a residual.
export function projectMathematics(tree) {
  const wan = tree.model === 'wan';
  const members = new Map();
  function collect(key, family, label, value, ids, focus, secondary = []) {
    const target = tree.records.get(focus);
    if (!target || !mathById.has(family)) throw Error('数学节点缺少落点 ' + key);
    const group = {
      ...target, id: 'm-' + key, label, value, focus, family, secondary, parents: [],
      math: true, group: false, members: [], first: Infinity, last: -1,
    };
    for (const id of ids) {
      const node = tree.records.get(id);
      if (!node) throw Error('数学节点缺少操作 ' + id);
      for (const leaf of node.group ? node.children : [id]) {
        if (members.has(leaf)) throw Error('数学节点重复归属 ' + leaf);
        members.set(leaf, group);
        group.members.push(leaf);
        const atom = tree.records.get(leaf);
        group.first = Math.min(group.first, atom.first);
        group.last = Math.max(group.last, atom.last);
      }
    }
    if (!group.members.includes(focus)) throw Error('操作在抽象范围之外 ' + focus);
  }
  function repeat(key, unit, lower, upper) {
    if (lower > upper) return;
    const ids = Array.from({ length: upper - lower + 1 }, (_, i) => unit + (i + lower));
    const interval = lower === upper ? String(lower + 1) : (lower + 1) + '–' + (upper + 1);
    const step = unit === 'step';
    collect(key, step ? 'advance' : 'relay', (step ? '预测 ' : '主干层 ') + interval,
      (step ? 'x' : 'r') + '[' + lower + '] → ' + (step ? 'x' : 'r') + '[' + (upper + 1) + ']',
      ids, key === 'before' || key === 'prior' ? ids.at(-1) : ids[0]);
  }

  collect('source', 'reuse', '请求输入', '文字 · 画面', ['prompt', 'image','canvas'], 'image');
  if (wan) {
    collect('text', 'reuse', '文字条件', 'C = E(y)', ['tokenize','t5Lengths','t5'], 't526');
    collect('vision', 'reuse', '首帧与掩码', 'm · z(ref)', ['pad', 'vae', 'mask','conditioning'], 'conditioning', ['address']);
    collect('noise', 'advance', '初始状态', 'x[0]', ['noise'], 'noise');
  } else {
    collect('text', 'reuse', '图文读出', 'C = h[50]', ['prepareText','qwenInputs','wordRows','visionPatch','visionMap','vision', 'merge', 'language', 'condition','textTags'], 'condition');
    collect('vision', 'reuse', '关键帧条件', 'E(y) + 轻噪声', ['framePixels','vaeStats','vae', 'refNoise', 'reference'], 'refNoise', ['address']);
    collect('layout', 'address', '网格规格', '帧数 · 时长', ['layout'], 'layout');
    collect('packed', 'address', '整理目标行', 'V × 96, A × 32', ['vnoise', 'anoise', 'vrows', 'arows'], 'vrows');
    collect('noise', 'advance', '双路初值', 'xᵥ[0], xₐ[0]', ['noise'], 'noise');
    collect('coords', 'address', '分配行与坐标', 'i ↔ (t,h,w)', ['position'], 'position');
    collect('phase', 'address', '构造旋转表', 'cos θ, sin θ', ['poswave'], 'poswave');
    collect('timeIndex','address','调制行索引','3i + m',['adaIndex'],'adaIndex');
  }
  collect('grid', 'advance', '采样网格', wan ? 'σ[0…4]' : 'tᵥ · tₐ', ['grid'], 'grid');
  repeat('prior', 'step', 0, tree.step - 1);
  collect('clock', 'advance', wan ? '选择专家' : '读取双时钟', wan ? 'e(σ)' : 'tᵥ[k], tₐ[k]', ['clock'], 'clock');
  collect('time', 'advance', '时间调制', 'e = φ(t)', ['time', 'mod'], 'time', ['projection']);
  if (wan) {
    collect('phase','address','读取专家旋转表','22 + 21 + 21',['freqs'],'freqs');
    collect('input', 'projection', '局部映射', 'P[x,m,z]', ['concat', 'patchConv'], 'patchConv', ['address', 'reuse']);
    collect('packRows','address','补齐分块行','M ≤ N',['patchRows','validLength','patch'],'patch',['projection']);
    collect('map', 'reuse', '专家映射', 'Cₑ = Tₑ(C)', ['padText', 'textUp', 'text'], 'text', ['projection']);
    collect('coords', 'address', '原位置', 'p = (t,h,w)', ['position'], 'position');
  } else {
    collect('map', 'reuse', '精炼条件', 'F(C)', ['embed', 'refine', 'refined'], 'refined', ['norm']);
    collect('video', 'projection', '视觉映射', '96 → 5376', ['video'], 'video');
    collect('audio', 'projection', '音频映射', '32 → 5376', ['audio'], 'audio');
    collect('input', 'address', '按原行合并', 'scatter(i)', ['patch'], 'patch', ['projection']);
  }
  repeat('before', 'layer', 0, tree.layer - 1);
  collect('residual', 'relay', '本层入口', 'r[' + tree.layer + ']', ['residual'], 'residual');
  collect('params', 'gate', '选取调制量', wan ? 'e + b' : '3i + m', ['params'], 'params');
  collect('norm', 'norm', '归一化与调制', wan ? 'a · LN(r) + b' : 'a · RMS(r) + b', ['norm', 'conditioned'], 'norm', ['gate']);
  if (wan) {
    for(const id of ['q','k']) {
      collect(id,'projection',id==='q'?'构造查询':'构造键',id.toUpperCase(),[id],id);
      collect(id+'Norm','norm',id.toUpperCase()+' 拆头前归一化','RMS · 5120',[id+'norm',id+'heads'],id+'norm');
    }
  } else {
    collect('qkv', 'projection', '构造查询与键', 'Q, K', ['q', 'k', 'qheads', 'kheads'], 'q');
    collect('qkNorm', 'norm', '逐头归一化', 'RMS · 128', ['qnorm', 'knorm'], 'qnorm');
  }
  collect('values', 'projection', '值分支', 'V', ['v', 'vheads'], 'vheads');
  collect('rotate', 'address', '相对位置', 'Rᵢᵀ Rⱼ', ['qrope', 'krope'], 'qrope');
  if (wan) collect('packedKeys','address','截取有效键值','M ≤ N',['qPacked','kPacked','vPacked'],'kPacked',['mass']);
  collect('read', 'mass', wan ? '自注意力' : '联合读取', wan ? 'U / Z' : 'ΣUₘ / ΣZₘ', ['scores', 'scaled', 'prob', 'context'], 'prob');
  collect('out', 'projection', '合头投影', wan ? '5120 → 5120' : '7168 → 5376', ['out'], 'out');
  collect('self', 'gate', '注意力写回', 'r + g ⊙ Wₒ a', ['gate', 'afterSelf'], 'gate', ['relay']);
  if (wan) {
    collect('norm3', 'norm', '视频查询', 'Q(LN₃(r))', ['ln3', 'crossq'], 'ln3', ['projection']);
    collect('kv', 'reuse', '文本键与值', 'K(Cₑ), V(Cₑ)', ['crossk', 'crossv'], 'crossk', ['projection']);
    collect('cross', 'mass', '跨模态读取', 'Uₜ / Zₜ', ['crossscores', 'crossscaled', 'crossprob', 'crosscontext'], 'crossprob');
    collect('crossWrite', 'gate', '直接相加', 'r + CA', ['crossout', 'afterCross'], 'afterCross', ['projection']);
  }
  collect('norm2', 'norm', '前馈归一化', wan ? 'LN₂(r)' : 'RMS(r)', ['norm2', 'affine'], 'norm2');
  collect('ff', 'projection', '逐行特征映射', wan ? 'W₂ GELU(u)' : 'W₂(v ⊙ SiLU(u))',
    wan ? ['up', 'act', 'down'] : ['up', 'glu', 'silu', 'act', 'down'], 'down', ['gate']);
  collect('ffgate', 'gate', '前馈门控', 'g ⊙ f', ['ffgate'], 'ffgate');
  collect('after', 'relay', '层间交接', 'r[' + (tree.layer + 1) + ']', ['afterFFN'], 'afterFFN', ['gate']);
  repeat('tail', 'layer', tree.layer + 1, tree.spec.layers - 1);
  collect('final', 'norm', '末端归一化', wan ? 'LN(r)' : 'RMS(r)', ['final', 'scale'], 'final');
  collect('head', 'projection', '视频速度', wan ? '5120 → 64' : '5376 → 96', ['vhead', 'vout'], 'vhead', ['address']);
  if (!wan) {
    collect('ahead', 'projection', '音频速度', '5376 → 32', ['ahead', 'aout'], 'ahead', ['address']);
    collect('selection', 'address', '取生成目标', 'i ∈ target', ['targetV'], 'targetV');
    collect('soundUpdate', 'advance', '音频推进', 'xₐ + Δtₐ vₐ', ['nextA'], 'nextA');
  }
  collect('update', 'advance', '视频推进', wan ? 'x − h v' : 'xᵥ + Δtᵥ vᵥ', ['nextV'], 'nextV');
  repeat('later', 'step', tree.step + 1, tree.spec.calls - 1);
  collect('pixels', 'support', '画面重建', 'Dᵥ(zᵥ)', ['decode', 'rgb'], wan ? 'decode0' : 'unpack', ['address']);
  if (!wan) {
    collect('wave', 'support', '立体声重建', 'Dₐ(zₐ)', ['sound', 'stereo','sampleRate'], 'mono');
    collect('delivery','support','交付音画','(V, A, fₛ)',['delivery'],'delivery');
  }

  const view = projectReadings(tree, leaf => {
    const item = members.get(leaf.id);
    if (!item) throw Error('数学图遗漏操作 ' + leaf.id);
    return item;
  });
  view.kind = 'math';
  return view;
}

export function mathAt(projection, operation) {
  const id = operation.group ? operation.children[0] : operation.id;
  return projection.nodes.get(projection.owner.get(id));
}
