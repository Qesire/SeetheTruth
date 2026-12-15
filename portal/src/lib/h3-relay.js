import { requiredNodes } from './functional-timeline.js';

// Structural paths for a one-row intervention. "read" is already past
// attention and head concatenation, but before any output projection.
// Only the dependencies needed for the question are shown, with the
// other rows, masks, modulation, and layer inputs held fixed.
const serial = {
  input: [], read: ['input'], write: ['input', 'read'], feed: ['write'],
  out: ['write', 'feed'], next: ['out'],
};
const parallel = {
  input: [], read: ['input'], feed: ['input'], mix: ['read', 'feed'],
  out: ['input', 'mix'], next: ['out'],
};

export const orderTargets = [
  ['feed', '本层前馈分支'],
  ['out', '本层视频输出'],
  ['next', '下一层文字读出'],
];
const orderNotes = {
  feed: 'H3 先把车头位置读到的内容加回视频行，前馈网络随后读取更新过的这一行。混元两条分支取自同一份入口，MLP 的激活保持原样。',
  out: '两边的视频输出都可能变化。H3 的变化还能沿残差绕过前馈分支。混元将两个分支拼接、投影，再经过门控加回输入。',
  next: '本层的文字查询已读过原输入。要把刚改过的车头读出传给文字，得等下一层把更新后的视频行变成新的键和值。',
};

function ancestors(reads) {
  const graph = new Map(Object.entries(reads).map(([id, deps]) => [id, { reads: deps }]));
  return Object.fromEntries([...graph.keys()].map(id => [id, requiredNodes([id], graph)]));
}

function orderPath(reads, target) {
  const upstream = ancestors(reads);
  const active = Object.keys(reads).filter(id =>
    upstream[target].has(id) && upstream[id].has('read'));
  return {
    active,
    reachable: active.includes(target),
    edges: Object.entries(reads).flatMap(([to, inputs]) =>
      inputs.map(from => ({ from, to, active: active.includes(from) && active.includes(to) }))),
  };
}
export function traceOrder(target) {
  if (!orderTargets.some(([id]) => id === target)) throw new RangeError('Unknown order target');
  return {
    target, h3: orderPath(serial, target), hunyuan: orderPath(parallel, target),
    note: orderNotes[target],
  };
}

export const relaySources = [['video', '视频行'], ['text', '文字行'], ['audio', '音频行']];
export const relayDepths = [['penultimate', '倒数第二层'], ['last', '最后一层']];
const middleNotes = {
  video: '下一层音频查询可以读到车头位置的新特征。因此画面的这次写回有机会影响声音预测，视频预测也保留了这条路径。',
  text: '下一层画面和声音都能读这行文字。如果文字带来了鸣笛时机的线索，两路预测都有机会用到它。',
  audio: '下一层的车头位置可以读到新的声音特征。声音的这次写回有机会同时影响画面和声音预测。',
};
const lastNotes = {
  video: '车头这一行还会进入自己的视频预测。同一次前向里，声音已经没有下一层注意力来读它。若继续去噪，更新后的视频可以在下一步影响声音。',
  text: '文字已经参与过最后一次联合读取。现在才改文字的前馈写回，两路目标预测都保持原样。若把改动提前一层，画面和声音就有机会读到它。',
  audio: '这一行只通向对应的音频预测。本次前向的视频预测保持原样。若继续去噪，更新后的声音可以在下一步影响画面。',
};

// H3, one request, default dense attention. One additional block at most.
// The last joint read can reach every source group. Final per-row processing
// and output index selection feed only the corresponding target rows to samplers.
export function traceRelay(source, depth) {
  if (!relaySources.some(([id]) => id === source)) throw new RangeError('Unknown source row');
  if (!relayDepths.some(([id]) => id === depth)) throw new RangeError('Unknown layer');
  const next = depth === 'penultimate';
  const full = relaySources.map(([id]) => id);
  const reads = {
    video: [], text: [], audio: [],
    videoRead: next ? full : ['video'],
    conditionRead: next ? full : [],
    audioRead: next ? full : ['audio'],
    videoPred: ['video', 'videoRead'],
    audioPred: ['audio', 'audioRead'],
  };
  const reach = ancestors(reads);
  const hit = id => reach[id].has(source);
  return {
    source, depth,
    receivers: ['videoRead', 'conditionRead', 'audioRead'].map(hit),
    predictions: ['videoPred', 'audioPred'].map(hit),
    labels: next ? ['视频行', '条件行', '音频行'] : ['取视频行', '略过文字', '取音频行'],
    note: (next ? middleNotes : lastNotes)[source],
  };
}

// Three equal-height lanes. The arrows start at the chosen source and
// converge on receiver centres without per-instance SVG marker ids.
export function relayLink(source, index) {
  const i = relaySources.findIndex(([id]) => id === source);
  if (i < 0 || !Number.isInteger(index) || index < 0 || index >= 3) {
    throw new RangeError('Invalid relay endpoint');
  }
  const a = 25 + 50*i, b = 25 + 50*index;
  return `M0 ${a} C23 ${a} 29 ${b} 58 ${b} m-8 -5 8 5 -8 5`;
}
