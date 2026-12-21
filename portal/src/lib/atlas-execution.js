// The tree owns the ordering and collapsible scopes. Only tensor reads create
// arrows. Repeated calls are addressed by (model, step, layer, local id).
import { MODELS, describeFloor } from './model-tower.js';
import { steps } from './wan-information-flow.js';
import { clocks } from './h3-behavior.js';
import { mechanismSteps } from './h3-execution-contract.js';
import * as ledger from './model-side-floors.js';
import { passage } from './atlas-lectures.js';
import { executionClock } from './atlas-time.js';
import { programRows } from './atlas-program.js';
import { repeatedRuns } from './atlas-repeats.js';

export const paths = {
  wan: { ...MODELS.wan, calls: steps.length, schedule: 'D4 · 无 CFG' },
  h3: { ...MODELS.h3, calls: 49, schedule: '示例 · 50 个网格点' },
};

export function executionTree(model, step = 0, layer = 0, {fused=false}={}) {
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
  let zone = 'request';

  function phase(key, label, url = spec.sourceUrl) {
    stage = key;
    section = label;
    source = url;
  }
  function register(id, label, value, detail, extra) {
    if (records.has(id)) throw Error('重复操作 ' + id);
    const record = { id, label, value, detail, stage, section, zone, source, parents: [...ancestors], ...extra };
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
          { source: row.source, path: row.path, unit: { stack:id, index:i, row } });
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
  op('image', image, 'RGB', [], wan ? '读取首帧，转换布局并按训练输入范围归一化。' : '读取给定画面及锚点，将画面缩放或裁剪到请求画布。');
  op('canvas', '生成规格', wan ? '帧数与潜网格' : '画布与锚点', ['image'], wan ? '从输入宽高和请求帧数确定对齐后的潜网格、有效块数和序列容量。' : '记录请求帧数、画布宽高和给定画面所在的时间端点。');
  if (wan) op('noise', '初始噪声', '视频 x₀', ['canvas'], '按生成规格初始化目标潜变量。');
  let text, media;
  group('encode', '编码条件', tower + ' · VAE', spec.foundation[0].body, () => {
    if (wan) {
      op('mask', '标记已知帧', '4 通道', ['canvas'], '将首帧有效位按时间压缩的分组重排。');
      op('tokenize','文字分词','词号 · 掩码',['prompt'],'词号用于查嵌入，掩码用于统计有效长度，在每层注意力内再次读取。');
      op('t5Lengths','保存有效长度','L ≤ S',['tokenize'],'编码前按样本求有效长度。末端切片只读这份长度，不需要重算掩码。');
      text = stack('t5', '文字编码', '24 层 · 宽 4096', ledger.t5Floors, ['tokenize'],null,
        i=>i>0&&i<=24?['tokenize']:i===26?['t5Lengths']:[]);
      op('pad', '补零帧', 'RGB 序列', ['image','canvas'], '保留首帧，把后续帧设为零。');
      const latent=stack('vae', '首帧 VAE', '16 通道', ledger.wanVaeEncoder, ['pad']);
      media=op('conditioning','组合首帧条件','4 + 16 通道',['mask',latent],'掩码先于首帧潜变量。组合出的 20 通道条件会随请求保留，供每轮预测使用。');
    } else {
      op('prepareText','图文预处理','ID · 像素 · 标签',['prompt','image'],'图像预处理产生视觉网格，按每帧保留的视觉行数放置占位符，拼接提示词并记录模态标签。');
      op('qwenInputs','准备图文输入','词号 · 网格 · 图块',['prepareText'],'按处理器约定生成模态类型，在执行设备准备图文输入。');
      op('wordRows','嵌入占位序列','C × 5120',['qwenInputs'],'先按 ID 查嵌入表，图像位置随后由视觉特征填充。');
      op('visionPatch', '视觉分块', '宽 1152', ['qwenInputs'], '图像经 2×16×16 分块嵌入与位置处理后，进入视觉 Transformer。', { source: ledger.hs.qwenModel });
      op('visionMap','视觉旋转表','相位 · 分段行界',['qwenInputs','visionPatch'],'从图块网格和当前行数生成每层沿用的旋转相位和累计行界。视觉注意力按这份表分段。',{source:ledger.hs.qwenModel});
      const vision = stack('vision', '视觉编码', '27 层 · 宽 1152', ledger.visionFloors, ['visionPatch'], (_, i) => '视觉层 ' + (i+1),()=>['visionMap']);
      op('merge', '合并图像行', '2×2 → 5120', [vision], '相邻的视觉行合并后填入图文序列。');
      group('language', '图文编码', '64 层 · 取第 50 层', '第 50 层后保存条件。最后 14 层继续执行，但没有通往条件端口的回边。', () => {
        // The three DeepStack taps are read after blocks 0, 1 and 2.
        let prev = op('tokens', '填入视觉行', '宽 5120', ['wordRows', 'merge','qwenInputs'], ledger.languageFloors[0].input);
        op('languageMap','图文旋转表','相位 · 因果掩码',['tokens','qwenInputs'],'语言栈沿用同一份多轴位置嵌入和因果掩码。前缀只允许读到当前位置。',{source:ledger.hs.qwenModel});
        ledger.languageFloors.forEach((row, i) => {
          prev = op('lang' + i, '图文层 ' + (i+1), '宽 5120', [prev,'languageMap'], [row.operation, row.output, row.note].join(' '),
            { source: row.source, path: row.path, unit: { stack:'language', index:i, row } });
          if (Number.isInteger(row.deepstackInjection)) {
            const from=row.deepstackInjection;
            prev=op('tap'+i,'加视觉特征','视觉 '+(from+1)+' → 图文 '+(i+1),
              [prev,'vision'+from,'tokens'],row.note,{source:ledger.hs.qwenModel+'#L855-L882'});
          }
        });
        op('finalText', '末端归一化', '未作条件', [prev], '完整图文模型执行末端归一化。H3 读取此前保存的中间层。');
      });
      text = op('condition', '取图文条件', 'hidden_states[50]', ['lang49'], '读取图文第 50 层（源码索引 49）的输出，保留 5120 维。');
      op('textTags','保存图文标签','C 个标签',['prepareText'],'将预处理时记录的图文标签存入本次请求状态。');
      op('framePixels','关键帧换轴','RGB · 单帧',['image'],'逐张送入设备，将三个颜色通道换到前面，补批次与时间轴。');
      op('vaeStats','两套统计量','RGB · 24 潜通道',['framePixels'],'潜变量统计量在主机上准备，像素统计量对齐图像设备。在编码器两端分别读取。');
      const latent = stack('vae', '关键帧 VAE', '6 级 · 24 通道', ledger.videoEncoderFloors, ['framePixels'],null,
        i=>i===0||i===19?['vaeStats']:[]);
      op('layout','对齐潜序列','时长 · 高 · 宽',['canvas'],'按视频分块约束对齐帧数，推导潜帧、空间网格和每声道的潜序列长度。',{source:ledger.hs.before+'#L379-L426'});
      op('position','分配原始坐标','三轴坐标与标签',['textTags','layout'],'先按标签、网格尺寸与参考锚点预留 C、R、A、V 行，写入三轴坐标、模态标签与各路行索引。此时尚未生成目标噪声。',{source:ledger.hs.before+'#L428-L455'});
      op('refNoise', '条件加噪', '每次请求一次', [latent], '给定画面的潜变量只加一次轻噪声，后续预测都读同一份条件。', { source: ledger.hs.before + '#L962-L974' });
      media = op('reference', '关键帧分块', '24 × 1×2×2', ['refNoise'], '条件行保留原始坐标，和待生成的视频行分别存放。', { source: ledger.hs.before + '#L962-L974' });
    }
  });
  const fixed = [text, media, wan?'canvas':'position'];
  if (!wan) {
    phase('entry', '请求准备', ledger.hs.before);
    group('initial', '目标与坐标', '视频与音频 x₀', h3('inputs').operation, () => {
      op('vnoise', '视频噪声', '24 通道', ['layout'], '为整段待生成视频准备目标噪声。');
      op('vrows', '视频分块', '24 × 1×2×2', ['vnoise'], h3('patch').operation);
      op('anoise', '音频噪声', '双声道', ['layout'], '本例按声道优先直接抽取 A × 32 的目标噪声。每声道每秒有 40 行。');
      op('arows', '交付声道行', '每行 32', ['anoise'], '先排左声道，再排右声道。传入已有音频潜变量时才需要换轴并展平。');
      op('noise', '装入初值', '视频与音频 x₀', ['vrows', 'arows', media], '把不变的参考行接在目标视频之前，音频单独保存。图中分别追踪前缀和可更新的两份目标。');
    });
  }
  op('grid', '采样网格', spec.schedule, wan ? [] : ['position'], wan ? 'σ = 1, 0.9375, 0.83333…, 0.625, 0。专家次序为高、高、低、低。' : '先设两组 50 点网格，再按保留的位置为每次预测生成去重时刻和逐行反查索引。视频和音频分别取 shift 12 与 3。', { stage: 'loop' });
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
  zone = 'entry';
  phase('loop', '前序采样', wan ? '' : ledger.hs.denoise);
  const state = step ? range('prior', 0, step - 1, 'step', ['noise'], ['grid', ...fixed]) : 'noise';
  phase('entry', stepId + ' · ' + expert);
  const time = wan ? 'σ = ' + compact(call.sigma) : 'tᵥ = ' + compact(call.video) + ' / tₐ = ' + compact(call.audio);
  group('entry', '装配本步输入', expert, spec.foundation[2].body + ' ' + time, () => {
    op('clock', wan ? '选择专家' : '读取双时钟', wan ? 'σ = ' + compact(call.sigma) : '视频 / 音频', ['grid'],
      time + '。' + (wan ? spec.foundation[1].body : '视频与音频各自用当前步的时间。'));
    if (wan) {
      op('freqs','旋转表就位','22 + 21 + 21 对',['clock'], '检查当前专家频率表的设备。仅在与卷积权重设备不同时转移，本轮所有层的 Q、K 都读取它。');
      op('concat', '拼接通道', '16 + 4 + 16', [state, media], '将当前 16 通道潜变量接到 20 通道固定条件之前，后者包含 4 通道掩码和 16 通道首帧。');
      op('patchConv', '视频卷积', '1×2×2 → 5120', ['concat', 'clock'], '每 1×2×2 个位置共 144 个数，投影为 5120 通道。先保持网格，再展开成行。');
      op('position', '保存分块网格', '帧 · 高 · 宽', ['patchConv'], '从展平前的卷积输出提取每份样本的网格。各层旋转和末层反分块共用这三个轴。');
      op('patchRows','展平成行','M × 5120',['patchConv'],'M 是原始网格的有效块数。先沿时空三轴展开，再把行轴移到通道之前。');
      op('validLength','读取有效行数','每样本一个 M',['patchRows'],'自注意力只从有效键和值中读取，补齐行不参与分母。');
      op('patch','补齐视频行','M → N',['patchRows','validLength','canvas'],'先核对有效行数 M 不超过请求容量 N。按需补零，再沿批次轴合并，作为第 1 层的输入。');
      op('padText', '补齐文本', '512 × 4096', [text], '把 UMT5 返回的有效文字行补到 512 行。');
      op('textUp', '映射文本', '4096 → 5120', ['padText', 'clock'], '使用当前专家的第一层文本线性投影。');
      op('text', '激活与投影', '5120 → 5120', ['textUp'], '经过 GELU 和第二次线性投影后，文本条件供各层交叉注意力读取。', { probe: 'text_context' });
    } else {
      op('poswave','构造旋转表','N × 96 × 2',['position','clock'],'核对坐标、模态标签和时间索引长度，按位置计算每轴 16 个相位，合并后复制为 96 维，求余弦和正弦，供本次预测每层读取。');
      op('embed', '映射图文', '5120 → 5376', [text], spec.foundation[1].body);
      const refined = stack('refine', '精炼条件', '2 层 · 宽 5376', ledger.refinerFloors, ['embed'], (_, i) => '精炼层 ' + (i+1));
      op('refined', '归一化条件', 'RMSNorm', [refined], '每次预测都对精炼结果做末端归一化。');
      op('video', '视频投影', '96 → 5376', [media, state], '关键帧条件与当前目标视频各占一组视觉行，使用同一视频投影。');
      op('audio', '音频投影', '32 → 5376', [state], h3('project').invariant);
      op('patch', '按索引写入', 'N × 5376', ['refined', 'video', 'audio', 'position'], '按图文条件、关键帧、目标音频、目标视频的顺序装配。保留原行、位置和模态标签。');
    }
    op('time', '嵌入时间', wan ? '宽 5120' : '256 → 5376', wan?['clock','canvas']:['clock'], wan ? '按请求容量展开每步时间。基础时间嵌入同时供主干调制与末端输出头读取。' : '每个不同的噪声时刻产生 256 维编码，第一层线性映射把它升至 5376 维。');
    op('mod', wan ? '生成调制量' : '共享时间嵌入', wan ? '6 × 5120' : '5376 → 2688', ['time'], wan ? '每个子层使用平移、缩放和门值三组向量。' : '经过激活与第二层投影，得到每个时刻的 2688 维向量。主干各层和输出头的调制投影共享这张表。');
    if (!wan) op('adaIndex','调制行索引','3i + m',['clock','position'],'逐行将时间类别乘 3，再加模态标签。同一个索引表供各层按需取参数。');
  });
  const shared = wan ? ['position','freqs','validLength','mod','text'] : ['poswave','mod','adaIndex'];
  const modulation = wan ? ['params'] : ['params','adaIndex'];
  zone = 'block';
  phase('attention', stepId + ' · 主干');
  const input = layer ? range('before', 0, layer - 1, 'layer', ['patch'], shared) : 'patch';
  phase('attention', stepId + ' · ' + layerId);
  op('residual', '层输入', 'N × ' + width, [input], floor.input.replace('S 个', 'N 个'), { probe: 'attention_input' });
  op('params', '本层调制', wan ? '6 × 5120' : '3 × 6 × 5376', ['mod'],
    wan ? '时间投影加上本层参数，取出注意力和前馈分支各自的缩放、偏移与门值。' : block('adaln').body, { path: floor.parameterScope });
  function attention(prefix, q, k, v) {
    const cross = Boolean(prefix);
    const packed=wan&&!cross;
    if (packed) {
      q=op('qPacked','整理全部 Q','N × 40 × 128',[q],'不传 q_lens。每份样本保留 N 个查询，包括补齐行，查询长度表也按 N 生成。');
      k=op('kPacked','收集有效 K','M × 40 × 128',[k,'validLength'],'按传入的有效长度表截取每个样本前 M 行，再按样本顺序拼接。');
      v=op('vPacked','收集有效 V','M × 40 × 128',[v,'validLength'],'使用与 K 相同的有效长度和样本顺序。每行仍有 40 个头。');
    }
    const size = cross ? 'N × 512' : packed?'N × M':'N × N';
    const sub = (id, title, value, reads, detail, probe) => op(prefix + id, title, value, reads, detail,
      { probe: (cross ? 'cross_' : '') + probe });
    const scores = sub('scores', '查询与键点积', size, packed?[q,k,'validLength']:[q,k], '每个头各算 QKᵀ。N 为隐藏序列行数。' +
      (cross ? '文字补到 512 行，context_lens 为空。' : packed?'M 为本样本的有效块数。序列容量 N 可能大于 M，只截取 K 和 V 的有效位置。':''), 'scores');
    const scaled = sub('scaled', '缩放分数', '÷ √128', [scores], '逐头按原生头宽 128 的平方根缩放。图中分解为数学操作，融合实现可避免写出完整分数矩阵。', 'scaled');
    const prob = sub('prob', wan ? '按行归一化' : '联合归一化', 'softmax · 键轴', [scaled],
      wan ? '每个查询只对可读的键求 softmax，权重之和为 1。' : block('joint').formula + '。' + h3('joint_softmax').operation, cross ? 'probabilities' : 'prob');
    const context = sub('context', '加权读取 V', 'P V · ' + heads, [prob, v], '对值向量按权重求和。权重的列与 V 的行必须采用同一顺序。', 'context');
    return sub('out', '合头投影', '宽 ' + width, [context], '拼接各头输出，投影回残差宽度。', cross ? 'out_bias' : 'out');
  }
  group('attention', wan ? '自注意力' : '联合注意力', heads, block(wan ? 'sa' : 'joint').formula, () => {
    op('norm', wan ? 'LayerNorm' : 'RMSNorm', '沿特征轴', ['residual'], block(wan ? 'norm-sa' : 'adaln').body, { probe: 'norm1' });
    op('conditioned', '缩放与偏移', 'N × ' + width, ['norm', ...modulation], block(wan ? 'norm-sa' : 'adaln').formula, { probe: 'conditioned' });
    for (const name of ['q', 'k', 'v']) {
      const tag = name.toUpperCase();
      let prev = op(name, '投影 ' + tag, '宽 ' + (spec.heads * 128), ['conditioned'], block('qkv').body, { probe: name + '_bias' });
      const normalize = () => op(name + 'norm', tag + ' 归一化', wan ? 'RMS · 5120' : 'RMS · 128', [prev],
        wan ? 'Q 和 K 在拆头之前沿整个投影宽度归一化。' : h3('qknorm').operation, { probe: name + '_norm' });
      if (wan && name !== 'v') prev = normalize();
      prev = op(name + 'heads', '拆分 ' + tag, heads, [prev], block('qkv').formula, { probe: name + '_heads' });
      if (name !== 'v') {
        if (!wan) prev = normalize();
        op(name + 'rope', '旋转 ' + tag, wan ? 'RoPE · 三轴' : 'RoPE · 96/128', wan?[prev,'position','freqs']:[prev,'poswave'], block('rope').body, { probe: name + '_rope' });
      }
    }
    attention('', 'qrope', 'krope', 'vheads');
    op('gate', '门控注意力', 'g ⊙ O', ['out', ...modulation], block(wan ? 'res-sa' : 'res-attn').body, { probe: 'gated_attention' });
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
    op('affine', '缩放与偏移', '宽 ' + width, ['norm2', ...modulation], '本层的第二组调制参数作用在归一化结果上。', { probe: 'ffn_conditioned' });
    op('up', wan ? '上投影' : '值投影', '宽 ' + spec.ffnWidth, ['affine'], block('ffn').formula, { probe: 'ffn_up_bias' });
    if (wan) op('act', 'GELU', 'tanh 近似', ['up'], '逐元素使用 GELU 的 tanh 近似。', { probe: 'ffn_act4d' });
    else {
      op('glu', '门投影', '宽 14336', ['affine'], '同一个投影同时产生值与门，按特征轴拆成两路。');
      op('silu', 'SiLU', 'g · sigmoid(g)', ['glu'], '对门分支逐元素激活。');
      op('act', '逐元素相乘', '宽 14336', ['up', 'silu'], block('ffn').formula);
    }
    op('down', '下投影', '宽 ' + width, ['act'], '从中间宽度投影回残差空间。', { probe: 'ffn_down_bias' });
    op('ffgate', '门控前馈', 'g ⊙ f', ['down', ...modulation], '按行读取前馈写回门，调节各通道贡献。', { probe: 'ffn_gated' });
    op('afterFFN', '写回残差', 'N × ' + width, [skip, 'ffgate'], block('res-ffn').formula, { probe: 'after_ffn' });
  }, { probe: 'after_ffn' });
  phase('write', stepId + ' · 主干');
  const hidden = layer + 1 === spec.layers ? 'afterFFN' : range('after', layer + 1, spec.layers - 1, 'layer', ['afterFFN'], shared);
  zone = 'output';
  phase('loop', stepId + ' · 读出与更新');
  group('head', '输出速度', wan ? '16 通道' : '视频与音频', spec.roof[0].body, () => {
    op('final', '末端归一化', wan ? 'LayerNorm' : 'RMSNorm', [hidden], spec.roof[0].body);
    op('scale', '按时间调制', '宽 ' + width, wan ? ['final', 'time'] : ['final', 'mod', 'clock'], wan ? '输出头用基础时间嵌入和自己的两组参数生成缩放与偏移。' : '把共享的 2688 维时间嵌入映射为 2 × 5376，只按时间索引取缩放与偏移。主干内部按时间与模态查表。');
    op('vhead', '视频投影', wan ? '5120 → 64' : '5376 → 96', ['scale'], spec.roof[0].body);
    if (!wan) op('ahead', '音频投影', '5376 → 32', ['scale'], '先计算所有行的音频头，再取音频索引。');
    op('vout', wan ? '还原视频块' : '取视觉行', wan ? '16 × T × H × W' : '每行 96', ['vhead', 'position'], wan ? '按原网格取有效行，把 64 维行还原为 1×2×2 个 16 通道体素。' : '按 video_indices 取出视觉条件行和目标视频行，两组都已经过视频头。');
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
  zone = 'decode';
  phase('decode', '末步之后', wan ? ledger.wanVaeDecoder[0].source : ledger.hs.decoders);
  if (wan) {
    const rgb = stack('decode', '视频解码', 'VAE · 16 → RGB', ledger.wanVaeDecoder, [later || 'nextV']);
    op('rgb', '视频', 'RGB', [rgb], spec.roof[2].body);
  } else {
    group('decode', '画面解码', '36 层 ViT', spec.roof[2].body, () => {
      op('unpack', '还原视频网格', '96 → 4 × 24', [later || 'nextV'], '去掉参考位置，按局部块拆轴、换轴和合并，恢复视频潜网格。');
      op('videoIn','解码入口投影','24 → 2048',['unpack'],ledger.videoDecoderFloors[0].input);
      op('videoAngles','解码旋转表','(B+5) × 48',['videoIn'],'在分片的时间、高度和宽度上生成归一化网格。附加位置使用零坐标，每个头仅旋转前 48 维。');
      const result = stack('decoder', '解码器主干', '36 层 · 宽 2048', ledger.videoDecoderFloors, ['videoIn'], (_, i) => '解码层 ' + (i+1),()=>['videoAngles']);
      op('pixels', '投影与拼接', '每行 3072', [result], ledger.videoDecoderFloors.at(-1).output + ledger.videoDecoderFloors.at(-1).note);
    });
    group('sound', '立体声解码', '7 级 BigVGAN', spec.roof[2].body, () => {
      op('mono', '拆分左右声道', '2 × 32 × U', [later || 'nextA'], '按声道拆成两条时间序列，交换时间和通道轴并请求连续布局。视频解码完成后再取用。');
      op('audioIn','声道解码投影','32 → 2048 → 1024',['mono'],ledger.audioDecoderFloors[0].input, { source: ledger.hs.audioVae });
      stack('amp', '波形上采样', '总倍率 800', ledger.audioDecoderFloors, ['audioIn'], (_, i) => '上采样级 ' + (i+1));
      op('wave', '生成两路波形', '2 × 1 × 800U', ['amp6'], ledger.audioDecoderFloors.at(-1).output, { source: ledger.hs.audioVae });
    });
    op('rgb', '保存视频', 'RGB', ['pixels'], '按需后处理并把画面写入返回状态。声道解码期间保留这份结果。', {source:ledger.hs.decoders+'#L191-L197'});
    op('stereo', '保存立体声', '1 × 2 × 800U', ['wave'], '把两条独立波形换轴为一个样本的左右声道。', {source:ledger.hs.decoders+'#L251-L252'});
    op('sampleRate','写入采样率','32 kHz',[],'从组件读取采样率，随音频一起写回。',{source:ledger.hs.decoders+'#L253'});
    op('delivery','交付音画','3 个独立字段',['rgb','stereo','sampleRate'],'交付已保存的视频、立体声和采样率。三个字段共同返回，不拼接张量，也不推断音画已经对齐。',{source:ledger.hs.decoders+'#L255-L256'});
  }
  for (const n of records.values()) n.lecture = passage(model, n);
  const tree = { model, spec, records, leaves, step, layer, time, expert, floor, fused:!wan&&fused };
  tree.clock = executionClock(tree, programRows(tree));
  return tree;
}

// Project every read through the nearest visible ancestor. Retain the leaf
// pairs so a folded edge always has concrete producers and consumers.
export function projectExecution(tree, expanded = new Set(), selected, peer) {
  // The focused view contracts repeated code. The uncontracted projection
  // remains available to source checks and to callers inspecting every read.
  const folded = selected ? repeatedRuns(tree,expanded,selected,peer) : null;
  const view = projectReadings(tree, leaf => folded?.runs.get(leaf.id) ||
    tree.records.get(leaf.parents.find(parent => !expanded.has(parent)) || leaf.id));
  if (folded?.pivot) Object.assign(view,{pivot:folded.pivot,peer});
  return view;
}

export function projectReadings(tree, representative) {
  const owner = new Map();
  const nodes = new Map();
  const links = new Map();
  for (const leaf of tree.leaves) {
    const item = representative(leaf);
    const id = item.id;
    owner.set(leaf.id, id);
    if (!nodes.has(id)) nodes.set(id, { ...item, inputs: [], outputs: [], members: [] });
    nodes.get(id).members.push(leaf.id);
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
  const rows = [];
  const graph = { nodes, rows, owner, links: [...links.values()] };
  // Use the completion of each projected result, not the first hidden
  // operation. Some independent branches interleave after contraction.
  const grouped = new Map();
  for (const node of nodes.values()) {
    node.startTick = tree.clock.tickAt(node.first);
    node.tick = tree.clock.tickAt(node.last);
    const end=tree.clock.at(node.last);
    const last=tree.records.get(end.id);
    node.offset=last.offset;
    node.parallel=last.parallel;
    node.fused=last.fused;
    node.finish=end.id;
    if (!grouped.has(node.tick)) grouped.set(node.tick, []);
    grouped.get(node.tick).push(node);
  }
  for (const tick of [...grouped.keys()].sort((a,b)=>a-b)) {
    const row = grouped.get(tick).sort((a,b)=>a.last-b.last);
    for (const n of row) {
      n.rank = rows.length;
      for (const id of n.inputs) {
        const input=nodes.get(id);
        if (input.last>=n.first || input.tick+input.offset>=n.tick+n.offset)
          throw Error('先后顺序重叠 ' + id + ' → ' + n.id);
      }
    }
    rows.push(row);
  }
  return graph;
}
