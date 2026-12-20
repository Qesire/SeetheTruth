import { requiredNodes } from './functional-timeline.js';
import { traceStep } from './wan-information-flow.js';

// One edit at the first block input, after modality projections / text refinement.
// Follow a *different* row. A denoising step starts from the original conditioning
// and sampled target latents, never from the previous block's text hidden state.
export const sources = [
  { id: 'video', label: '视频行', wanColumn: 0, h3Input: 'videoIn' },
  { id: 'text', label: '文本行', wanColumn: 2, h3Input: 'text' },
  { id: 'audio', label: '音频行', wanColumn: null, h3Input: 'audioIn' },
];
export const moments = [
  { id: 'read', label: '首次自注意力' },
  { id: 'layer', label: '下一层入口' },
  { id: 'step', label: '下一步入口' },
];

export const explanations = {
  video: {
    read: '在车身所在的位置改一行。两边的路灯位置都有机会读到它。H3 的文本行和音频行也能直接读到这处视频特征。',
    layer: 'H3 的文本行刚读过画面。下一层视频查询现在能读到含有画面信息的文本键和值。Wan 继续从原来的文本上下文投影键和值。',
    step: '下一步重新取用原提示词。先前的画面差异可经视频采样保留，H3 还多了一条经音频采样返回的路径。',
  },
  text: {
    read: '只换一行已经编码的文本特征。Wan 首先在视频内部匹配。H3 从首轮联合注意力起，就让视频和音频直接读取这行文本。',
    layer: 'Wan 在同一层稍后的交叉注意力中读到文字，更新后的画面随残差进入下一层。H3 连其他文本行也能带着这次读取的结果往下走。',
    step: '撤回这次文本改动，保留采样器刚写回的状态。下一步的画面仍可能不同。H3 的新音频也可以把上一轮的文字影响带回来。',
  },
  audio: {
    read: '改动 H3 待生成声音中的一行。画面可以直接读取这行，声音也可以同时读取原有画面。这里选择的 Wan 图生视频路径只生成视频。',
    layer: 'H3 的文字在首轮就能读到声音。若要借这份新文字再影响画面，最早要等到下一层。首轮各行并行读取同一份输入。',
    step: 'H3 的视频采样器读取视频预测，音频采样器读取音频预测。两份更新后的状态会在下一步重新相遇，音频变化也可经视频状态保留。',
  },
};

const wan = traceStep(0);
const h3Attention = requiredNodes(['attention']);
const h3Hidden = requiredNodes(['hidden']);
const h3Write = { video: requiredNodes(['videoNext']), audio: requiredNodes(['audioNext']) };

export function compareReach(sourceId) {
  const source = sources.find(s => s.id === sourceId);
  if (!source) throw new RangeError('Unknown intervention');
  const { wanColumn, h3Input } = source;
  const reachesWan = id => wanColumn !== null &&
    wan.find(row => row.id === id).reach[wanColumn] === 'here';
  const wanSelf = reachesWan('qkv');
  const wanCross = reachesWan('kv');
  const packed = h3Attention.has(h3Input);
  const viaLayer = packed && h3Hidden.has('attention');

  // Wan G14 reads video, then G16 uses a separate context. For the default
  // dense H3 processor, every query can read every valid row in the request.
  // The functional timeline distinguishes target prediction from sampler writes.
  const wanVideo = [
    wanSelf ? 'direct' : 'waiting',
    wanSelf ? 'residual' : wanCross ? 'cross' : 'absent',
    reachesWan('write') ? 'history' : 'absent',
  ];
  const h3 = target => [
    packed ? 'direct' : 'absent',
    viaLayer ? 'residual' : 'absent',
    target === 'text' ? 'condition' :
      viaLayer && h3Write[target].has(target + 'Pred') ? 'history' : 'absent',
  ];
  return {
    wan: {
      video: wanColumn === null ? moments.map(() => 'absent') : wanVideo,
      text: wanColumn === null ? moments.map(() => 'absent') : ['external', 'external', 'condition'],
    },
    h3: { video: h3('video'), text: h3('text'), audio: h3('audio') },
  };
}

export const states = {
  direct: '直接读取',
  waiting: '尚未接入',
  residual: '经残差传入',
  cross: '经交叉注意力',
  history: '经采样写回',
  condition: '取原条件',
  external: '只供读取',
  absent: '无此输入',
};
