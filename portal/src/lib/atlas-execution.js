// The tree owns the ordering and collapsible scopes. Only tensor reads create
// arrows. Repeated calls are addressed by (model, step, layer, local id).
import { MODELS, describeFloor } from './model-tower.js';
import { steps } from './wan-information-flow.js';
import { clocks } from './h3-behavior.js';
import { mechanismSteps } from './h3-execution-contract.js';
import * as ledger from './model-side-floors.js';
import { passage } from './atlas-lectures.js';

export const paths = {
  wan: { ...MODELS.wan, calls: steps.length, schedule: 'D4 · 无 CFG' },
  h3: { ...MODELS.h3, calls: 49, schedule: '示例 · 50 个网格点' },
};

export function executionTree(model, step = 0, layer = 0) {
  const spec = paths[model];
  if (!spec || !Number.isInteger(step) || step < 0 || step >= spec.calls ||
      !Number.isInteger(layer) || layer < 0 || layer >= spec.layers) throw RangeError('未知模型或执行位置');
  const wan = model === 'wan';
  const call = wan ? steps[step] : clocks(step);
  const expert = wan ? call.expert === 'H' ? '高噪声专家' : '低噪声专家' : '音画联合';
  const floor = describeFloor(model, layer, call.expert === 'L' ? 'low' : 'high');
  const width = spec.hidden;
  const heads = spec.heads + ' × 128';
  const records = new Map();
  const leaves = [];
  const ancestors = [];
  const layerId = '第 ' + (layer + 1) + ' 层';
  const stepId = '第 ' + (step + 1) + ' 次预测';
  let stage, section, source;

  function phase(key, label, url = spec.sourceUrl) {
    stage = key;
    section = label;
    source = url;
  }
  function register(id, label, value, detail, extra) {
    if (records.has(id)) throw Error('重复操作 ' + id);
    const record = { id, label, value, detail, stage, section, source, parents: [...ancestors], ...extra };
    records.set(id, record);
    return record;
  }
  function op(id, label, value, reads = [], detail = '', extra = {}) {
    const item = register(id, label, value, detail, { ...extra, reads });
    leaves.push(item);
    return id;
  }
  function group(id, label, value, detail, build, extra = {}) {
    const item = register(id, label, value, detail, { ...extra, group: true });
    const start = leaves.length;
    ancestors.push(id);
    build();
    ancestors.pop();
    item.children = leaves.slice(start).map(n => n.id);
  }
  function stack(id, label, value, rows, input, short, more = () => []) {
    group(id, label, value, rows[0].input + ' ' + rows.at(-1).output, () => {
      rows.forEach((row, i) => {
        const reads = i === 0 ? input : [id + (i - 1)];
        op(id + i, short ? short(row, i) : row.label, '序号 ' + (i + 1) + ' / ' + rows.length,
          [...reads, ...more(i)], [row.operation, row.note, row.output].filter(Boolean).join(' '),
          { source: row.source, path: row.path });
      });
    }, { source: rows[0].source });
    return id + (rows.length - 1);
  }
  const block = id => floor.operators.find(n => n.id === id);
  const h3 = id => mechanismSteps.find(n => n.id === id);
  const compact = n => Number(n.toFixed(5)).toString();
  const image = wan ? '首帧' : '关键帧';
  const tower = wan ? 'UMT5 · 24 层' : 'Qwen3-VL';
  phase('encode', '请求准备', wan ? spec.sourceUrl.replace('modules/model.py', 'image2video.py') : ledger.hs.encoders);
  op('prompt', '提示词', '文本 token', [], '提示词与图像是本次请求的固定条件。', { source: wan ? ledger.t5Floors[0].source : ledger.hs.encoders });
  op('image', image, 'RGB', [], wan ? '首帧与补零帧进入条件编码器。' : '图文条件和视频潜空间条件分别读取输入图像。');
  let text, media;
  group('encode', '编码条件', tower + ' · VAE', spec.foundation[0].body, () => {
    if (wan) {
      text = stack('t5', '文字编码', '24 × 4096', ledger.t5Floors, ['prompt']);
      op('pad', '补零帧', 'RGB 序列', ['image'], '保留首帧，把后续帧设为零。');
      media = stack('vae', '首帧 VAE', '16 通道', ledger.wanVaeEncoder, ['pad']);
      op('mask', '标记已知帧', '4 通道', ['image'], '将首帧有效位按时间压缩的分组重排。');
    } else {
      op('visionPatch', '视觉分块', '宽 1152', ['image'], '图像经 2×16×16 分块嵌入与位置处理后，进入视觉 Transformer。', { source: ledger.hs.qwenModel });
      const vision = stack('vision', '视觉编码', '27 × 1152', ledger.visionFloors, ['visionPatch'], (_, i) => '视觉层 ' + i);
      op('merge', '合并图像行', '2×2 → 5120', [vision], '相邻的视觉行合并后填入图文序列。');
      group('language', '图文编码', '64 层 · 取第 50 层', '第 50 层后保存条件。最后 14 层继续执行，但没有通往条件端口的回边。', () => {
        // The three DeepStack taps are read after blocks 0, 1 and 2.
        let prev = op('tokens', '嵌入图文', '宽 5120', ['prompt', 'merge'], ledger.languageFloors[0].input);
        ledger.languageFloors.forEach((row, i) => {
          prev = op('lang' + i, '图文层 ' + i, '宽 5120', [prev], [row.operation, row.output, row.note].join(' '),
            { source: row.source, path: row.path });
          if (i < 3) prev = op('tap' + i, '加视觉特征', 'DeepStack ' + i, [prev, 'vision' + [8, 16, 24][i]], row.note);
        });
        op('finalText', '末端归一化', '未作条件', [prev], '完整图文模型执行末端归一化。H3 读取此前保存的中间层。');
      });
      text = op('condition', '取图文条件', 'hidden_states[50]', ['lang49'], '固定读取图文 block 49 的输出，保留 5120 维。');
      const latent = stack('vae', '关键帧 VAE', '6 级 · 24 通道', ledger.videoEncoderFloors, ['image']);
      op('refNoise', '条件加噪', '每次请求一次', [latent], '给定画面的潜变量只加一次轻噪声，后续预测都读同一份条件。', { source: ledger.hs.before + '#L962-L974' });
      media = op('reference', '关键帧分块', '24 × 1×2×2', ['refNoise'], '条件行保留原始坐标，和待生成的视频行分别存放。', { source: ledger.hs.before + '#L962-L974' });
    }
  });
  const fixed = [text, media, wan ? 'mask' : 'position'];
  if (wan) op('noise', '初始噪声', '视频 x₀', [], '按生成规格初始化目标潜变量。');
  else {
    phase('entry', '请求准备', ledger.hs.before);
    group('initial', '目标与坐标', '视频与音频 x₀', h3('inputs').operation, () => {
      op('vnoise', '视频噪声', '24 通道', [], '为整段待生成视频准备目标噪声。');
      op('anoise', '音频噪声', '双声道', [], 'FL2VA 的目标声音从噪声开始。每声道每秒有 40 行。');
      op('vrows', '视频分块', '24 × 1×2×2', ['vnoise'], h3('patch').operation);
      op('arows', '展开声道', '每行 32', ['anoise'], '先排左声道，再排右声道。左右声道相同时刻使用相同的时间坐标。');
      op('noise', '目标初值', '视频与音频 x₀', ['vrows', 'arows'], '这是两份采样状态。每次预测都从它们的当前值出发。');
      op('position', '分配原始坐标', '三轴坐标与标签', [text, media, 'vrows', 'arows'], h3('positions').operation + '图文条件中的图像行可以使用视觉标签。');
    });
  }
  op('grid', '采样网格', spec.schedule, [], wan ? 'σ = 1, 0.9375, 0.83333…, 0.625, 0。专家次序为高、高、低、低。' : '本例使用 50 个网格点，末端点只用于计算增量。视频和音频分别取 shift 12 与 3。', { source: wan ? '' : h3('writeback').source, stage: 'loop' });
  const range = (id, start, end, unit, inputs, constants) => {
    const prediction = unit === 'step';
    const name = prediction ? '预测 ' : '主干层 ';
    const note = prediction ? '每步从更新后的潜变量重新装配输入，执行完整主干和采样。' :
      '每层读取上一层的残差，使用各自的参数执行同一组操作。';
    let previous = inputs;
    function repeat() {
      for (let index = start; index <= end; index++) {
        const tag = prediction ? (wan ? (steps[index].expert === 'H' ? '高噪声' : '低噪声') : '音画联合') : 'Block ' + index;
        previous = [op(unit + index, name + (index + 1), tag, [...previous, ...constants], note, { jump: { unit, index } })];
      }
    }
    if (start === end) repeat();
    else group(id, name + (start + 1) + '–' + (end + 1), '共 ' + (end - start + 1) + (prediction ? ' 步' : ' 层'), note, repeat);
    return previous[0];
  };
  phase('loop', '前序采样', wan ? '' : ledger.hs.denoise);
  const state = step ? range('prior', 0, step - 1, 'step', ['noise'], ['grid', ...fixed]) : 'noise';
  phase('entry', stepId + ' · ' + expert);
  const time = wan ? 'σ = ' + compact(call.sigma) : 'tᵥ = ' + compact(call.video) + ' / tₐ = ' + compact(call.audio);
  group('entry', '装配本步输入', expert, spec.foundation[2].body + ' ' + time, () => {
    op('clock', wan ? '选择专家' : '读取双时钟', wan ? 'σ = ' + compact(call.sigma) : '视频 / 音频', ['grid'],
      time + '。' + (wan ? spec.foundation[1].body : '视频与音频各自用当前步的时间。'));
    if (wan) {
      op('concat', '拼接通道', '16 + 4 + 16', [state, 'mask', media], '当前潜变量、掩码、首帧条件沿通道轴拼接。');
      op('patch', '视频卷积', '1×2×2 → 5120', ['concat', 'clock'], '专家的三维卷积把 36 通道局部块投影为 5120 维行。');
      op('padText', '补齐文本', '512 × 4096', [text], '把 UMT5 返回的有效文字行补到 512 行。');
      op('textUp', '映射文本', '4096 → 5120', ['padText', 'clock'], '使用当前专家的第一层文本线性投影。');
      op('text', '激活与投影', '5120 → 5120', ['textUp'], '经过 GELU 和第二次线性投影后，文本条件供各层交叉注意力读取。', { probe: 'text_context' });
      op('position', '位置坐标', '帧 · 高 · 宽', [], '由原视频分块网格生成位置，供 Q 和 K 旋转。');
    } else {
      op('embed', '映射图文', '5120 → 5376', [text], spec.foundation[1].body);
      const refined = stack('refine', '精炼条件', '2 × 5376', ledger.refinerFloors, ['embed'], (_, i) => '精炼层 ' + i);
      op('refined', '归一化条件', 'RMSNorm', [refined], '每次预测都对精炼结果做末端归一化。');
      op('video', '视频投影', '96 → 5376', [media, state], '关键帧条件与当前目标视频各占一组视觉行，使用同一视频投影。');
      op('audio', '音频投影', '32 → 5376', [state], h3('project').invariant);
      op('patch', '按索引写入', 'N × 5376', ['refined', 'video', 'audio', 'position'], '按图文条件、关键帧、目标音频、目标视频的顺序装配。保留原行、位置和模态标签。');
    }
    op('time', '嵌入时间', wan ? '宽 5120' : '256 → 5376', ['clock'], '时间嵌入同时供主干调制与末端输出头读取。');
    op('mod', '生成调制量', wan ? '6 × 5120' : '宽 2688', ['time'], wan ? '每个子层使用平移、缩放和门值三组向量。' : '投影后送到各层，按时间和模态生成调制参数。');
  });
  const shared = ['position', 'mod', ...(wan ? ['text'] : [])];
  phase('attention', stepId + ' · 主干');
  const input = layer ? range('before', 0, layer - 1, 'layer', ['patch'], shared) : 'patch';
  phase('attention', stepId + ' · ' + layerId);
  op('residual', '层输入', 'N × ' + width, [input], floor.input.replace('S 个', 'N 个'), { probe: 'attention_input' });
  op('params', '本层调制', wan ? '6 × 5120' : '6 × 3 × 5376', wan ? ['mod'] : ['mod', 'position'],
    wan ? '时间投影加上本层参数，取出注意力和前馈分支各自的缩放、偏移与门值。' : block('adaln').body, { path: floor.parameterScope });
  function attention(prefix, q, k, v) {
    const cross = Boolean(prefix);
    const size = cross ? 'N × L' : 'N × N';
    const sub = (id, title, value, reads, detail, probe) => op(prefix + id, title, value, reads, detail,
      { probe: (cross ? 'cross_' : '') + probe });
    const scores = sub('scores', '查询与键点积', size, [q, k], '每个头各算 QKᵀ。N 为隐藏序列行数，L 为有效文本长度。', 'scores');
    const scaled = sub('scaled', '缩放分数', '÷ √128', [scores], '逐头按原生头宽 128 的平方根缩放。图中分解为数学操作，融合实现可避免写出完整分数矩阵。', 'scaled');
    const prob = sub('prob', wan ? '按行归一化' : '联合归一化', 'softmax · 键轴', [scaled],
      wan ? '每个查询只对可读的键求 softmax，权重之和为 1。' : block('joint').formula + '。' + h3('joint_softmax').operation, cross ? 'probabilities' : 'prob');
    const context = sub('context', '加权读取 V', 'P V · ' + heads, [prob, v], '对值向量按权重求和。权重的列与 V 的行必须采用同一顺序。', 'context');
    return sub('out', '合头投影', '宽 ' + width, [context], '拼接各头输出，投影回残差宽度。', cross ? 'out_bias' : 'out');
  }
  group('attention', wan ? '自注意力' : '联合注意力', heads, block(wan ? 'sa' : 'joint').formula, () => {
    op('norm', wan ? 'LayerNorm' : 'RMSNorm', '沿特征轴', ['residual'], block(wan ? 'norm-sa' : 'adaln').body, { probe: 'norm1' });
    op('conditioned', '缩放与偏移', 'N × ' + width, ['norm', 'params'], block(wan ? 'norm-sa' : 'adaln').formula, { probe: 'conditioned' });
    for (const name of ['q', 'k', 'v']) {
      const tag = name.toUpperCase();
      let prev = op(name, '投影 ' + tag, '宽 ' + (spec.heads * 128), ['conditioned'], block('qkv').body, { probe: name + '_bias' });
      const normalize = () => op(name + 'norm', tag + ' 归一化', wan ? 'RMS · 5120' : 'RMS · 128', [prev],
        wan ? 'Q 和 K 在拆头之前沿整个投影宽度归一化。' : h3('qknorm').operation, { probe: name + '_norm' });
      if (wan && name !== 'v') prev = normalize();
      prev = op(name + 'heads', '拆分 ' + tag, heads, [prev], block('qkv').formula, { probe: name + '_heads' });
      if (name !== 'v') {
        if (!wan) prev = normalize();
        op(name + 'rope', '旋转 ' + tag, wan ? 'RoPE · 三轴' : 'RoPE · 96/128', [prev, 'position'], block('rope').body, { probe: name + '_rope' });
      }
    }
    attention('', 'qrope', 'krope', 'vheads');
    op('gate', '门控注意力', 'g ⊙ O', ['out', 'params'], block(wan ? 'res-sa' : 'res-attn').body, { probe: 'gated_attention' });
    op('afterSelf', '加回层输入', 'N × ' + width, ['residual', 'gate'], block(wan ? 'res-sa' : 'res-attn').formula, { probe: 'after_self' });
  }, { probe: 'after_self' });
  if (wan) group('cross', '交叉注意力', '视频读取文本', block('cross').formula, () => {
    op('ln3', 'LayerNorm 3', '宽 5120', ['afterSelf'], '对自注意力写回后的残差做归一化。', { probe: 'cross_norm3' });
    for (const name of ['q', 'k', 'v']) {
      op('cross' + name, '投影 ' + name.toUpperCase(), heads, [name === 'q' ? 'ln3' : 'text'],
        (name === 'q' ? '从视频残差生成查询。' : '从投影后的文本条件生成。') + (name === 'v' ? '直接拆头。' : '归一化后拆头，无旋转。'), { probe: 'cross_' + name + '_heads' });
    }
    const out = attention('cross', 'crossq', 'crossk', 'crossv');
    op('afterCross', '加回视频行', 'N × 5120', [out, 'afterSelf'], block('cross').formula + '。此处直接相加。', { probe: 'after_cross' });
  }, { probe: 'after_cross' });
  phase('write', stepId + ' · ' + layerId);
  const skip = wan ? 'afterCross' : 'afterSelf';
  group('write', '前馈与残差', wan ? 'GELU · 13824' : 'SwiGLU · 14336', block('ffn').formula, () => {
    op('norm2', wan ? 'LayerNorm 2' : 'RMSNorm', '沿特征轴', [skip], block('ffn').body, { probe: 'norm2_ffn' });
    op('affine', '缩放与偏移', '宽 ' + width, ['norm2', 'params'], '本层的第二组调制参数作用在归一化结果上。', { probe: 'ffn_conditioned' });
    op('up', wan ? '上投影' : '值投影', '宽 ' + spec.ffnWidth, ['affine'], block('ffn').formula, { probe: 'ffn_up_bias' });
    if (wan) op('act', 'GELU', 'tanh 近似', ['up'], '逐元素使用 GELU 的 tanh 近似。', { probe: 'ffn_act4d' });
    else {
      op('glu', '门投影', '宽 14336', ['affine'], '同一个投影同时产生值与门，按特征轴拆成两路。');
      op('silu', 'SiLU', 'g · sigmoid(g)', ['glu'], '对门分支逐元素激活。');
      op('act', '逐元素相乘', '宽 14336', ['up', 'silu'], block('ffn').formula);
    }
    op('down', '下投影', '宽 ' + width, ['act'], '从中间宽度投影回残差空间。', { probe: 'ffn_down_bias' });
    op('ffgate', '门控前馈', 'g ⊙ f', ['down', 'params'], '按行读取前馈写回门，调节各通道贡献。', { probe: 'ffn_gated' });
    op('afterFFN', '写回残差', 'N × ' + width, [skip, 'ffgate'], block('res-ffn').formula, { probe: 'after_ffn' });
  }, { probe: 'after_ffn' });
  phase('write', stepId + ' · 主干');
  const hidden = layer + 1 === spec.layers ? 'afterFFN' : range('after', layer + 1, spec.layers - 1, 'layer', ['afterFFN'], shared);
  phase('loop', stepId + ' · 读出与更新');
  group('head', '输出速度', wan ? '16 通道' : '视频与音频', spec.roof[0].body, () => {
    op('final', '末端归一化', wan ? 'LayerNorm' : 'RMSNorm', [hidden], spec.roof[0].body);
    op('scale', '按时间调制', '宽 ' + width, wan ? ['final', 'time'] : ['final', 'time', 'position'], wan ? '输出头用基础时间嵌入和自己的两组参数生成缩放与偏移。' : '只按时间索引选择缩放与偏移，主干内部按时间与模态查表。');
    op('vhead', '视频投影', wan ? '5120 → 64' : '5376 → 96', ['scale'], spec.roof[0].body);
    if (!wan) op('ahead', '音频投影', '5376 → 32', ['scale'], '先计算所有行的音频头，再取音频索引。');
    op('vout', wan ? '还原视频块' : '取视觉行', wan ? '16 × T × H × W' : '每行 96', wan ? ['vhead'] : ['vhead', 'position'], wan ? '把 64 维行还原为 1×2×2 个 16 通道体素。' : '按 video_indices 取出视觉条件行和目标视频行，两组都已经过视频头。');
    if (!wan) op('aout', '取音频行', '每行 32', ['ahead', 'position'], '选取目标音频的预测行。');
  });
  phase('loop', stepId + ' · 读出与更新', wan ? '' : ledger.hs.denoise);
  const updated = ['nextV'];
  if (wan) op('nextV', '更新潜视频', 'h = ' + compact(call.h), ['vout', state, 'grid'], 'xₖ₊₁ = xₖ − (σₖ − σₖ₊₁) vₖ。' + time + '。D4 讲义采用关闭 CFG 的单次预测。');
  else {
    op('targetV', '排除条件行', '只留生成目标', ['vout', 'position'], '采样器跳过关键帧条件的预测。下一次去噪仍读取请求准备阶段的原始条件。');
    for (const [key, tag, label] of [['video', 'V', '视频'], ['audio', 'A', '音频']]) {
      const dt = clocks(step + 1)[key] - call[key];
      op('next' + tag, '更新' + label, 'Δt = ' + compact(dt), [tag === 'V' ? 'targetV' : 'aout', state, 'grid'],
        'xₖ₊₁ = xₖ + Δt · vₖ。' + label + '时间从 ' + compact(call[key]) + ' 走到 ' + compact(clocks(step + 1)[key]) + '。');
    }
    updated.push('nextA');
  }
  const later = step + 1 < spec.calls ? range('later', step + 1, spec.calls - 1, 'step', updated, [...fixed, 'grid']) : null;
  phase('decode', '末步之后', wan ? ledger.wanVaeDecoder[0].source : ledger.hs.decoders);
  if (wan) {
    const rgb = stack('decode', '视频解码', 'VAE · 16 → RGB', ledger.wanVaeDecoder, [later || 'nextV']);
    op('rgb', '视频', 'RGB', [rgb], spec.roof[2].body);
  } else {
    group('decode', '画面解码', '36 层 ViT', spec.roof[2].body, () => {
      op('unpack', '还原视频网格', '24 → 2048', [later || 'nextV'], ledger.videoDecoderFloors[0].input);
      const result = stack('decoder', '解码器主干', '36 × 2048', ledger.videoDecoderFloors, ['unpack'], (_, i) => '解码层 ' + i);
      op('pixels', '投影与拼接', '每行 3072', [result], ledger.videoDecoderFloors.at(-1).output + ledger.videoDecoderFloors.at(-1).note);
    });
    group('sound', '立体声解码', '7 级 BigVGAN', spec.roof[2].body, () => {
      op('mono', '拆分左右声道', '32 → 2048 → 1024', [later || 'nextA'], ledger.audioDecoderFloors[0].input, { source: ledger.hs.audioVae });
      stack('amp', '波形上采样', '总倍率 800', ledger.audioDecoderFloors, ['mono'], (_, i) => '上采样级 ' + i);
      op('wave', '合并声道', '2 × 32 kHz', ['amp6'], ledger.audioDecoderFloors.at(-1).output, { source: ledger.hs.audioVae });
    });
    op('rgb', '视频', 'RGB', ['pixels'], '按分块坐标拼合生成画面。');
    op('stereo', '立体声', '32 kHz', ['wave'], '按声道顺序还原波形。');
  }
  for (const n of records.values()) n.lecture = passage(model, n);
  return { model, spec, records, leaves, step, layer, time, expert, floor };
}

// Project every read through the nearest visible ancestor. Retain the leaf
// pairs so a folded edge always has concrete producers and consumers.
export function projectExecution(tree, expanded = new Set()) {
  const owner = new Map();
  const nodes = new Map();
  const links = new Map();
  for (const leaf of tree.leaves) {
    const id = leaf.parents.find(parent => !expanded.has(parent)) || leaf.id;
    owner.set(leaf.id, id);
    if (!nodes.has(id)) nodes.set(id, { ...tree.records.get(id), inputs: [], outputs: [] });
  }
  for (const leaf of tree.leaves) {
    for (const read of leaf.reads) {
      const from = owner.get(read);
      const to = owner.get(leaf.id);
      if (!from) throw Error('没有生产者 ' + read);
      if (from === to) continue;
      const key = from + '/' + to;
      if (!links.has(key)) {
        links.set(key, { from, to, reads: [] });
        nodes.get(from).outputs.push(to);
        nodes.get(to).inputs.push(from);
      }
      links.get(key).reads.push([read, leaf.id]);
    }
  }
  // Rank only within a phase. Independent branches share a line when
  // possible. A new section starts strictly after the previous section.
  const rows = [];
  let first = 0;
  let section;
  for (const node of nodes.values()) {
    if (section !== node.section) {
      first = rows.length;
      section = node.section;
    }
    let rank = first;
    for (const input of node.inputs) {
      const parent = nodes.get(input);
      if (parent.rank == null) throw Error('输入次序错误 ' + input + ' → ' + node.id);
      rank = Math.max(rank, parent.rank + 1);
    }
    while (rows[rank]?.length >= 3) rank++;
    node.rank = rank;
    (rows[rank] ??= []).push(node);
  }
  return { nodes, rows, owner, links: [...links.values()] };
}
