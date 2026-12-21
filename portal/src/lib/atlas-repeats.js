// A run is a view of consecutive calls, never a new execution. The first
// address remains usable by the clock, the last call owns the visible output.
// Stages in the convolutional VAEs and audio upsampler differ in stride,
// channels or operator sequence and deliberately have no repeat rule.
const names = {
  layer: '主干层', step: '预测', vision: '视觉层', language: '图文层',
  t5: '文字层', decoder: '解码层',
};

// Unit indices are local to their parent. UMT5 embeds before block one,
// and language also contains the three injections and final norm.
export function units(tree,stack) {
  const list=tree.records.get(stack)?.children||[];
  return list.map(id=>tree.records.get(id)).filter(n=>n.unit?.stack===stack &&
    (stack!=='t5' || n.unit.row.kind==='t5_block'));
}

function repetition(n) {
  const {stack, index, row} = n.unit || {};
  if (n.jump) return {stack:n.jump.unit,index:n.jump.index,
    rule:n.jump.unit==='step' ? n.value : 'block'};
  if (!names[stack] || (stack==='t5' && row.kind!=='t5_block')) return;
  return {stack, index, rule:[row.kind,row.channels,row.width,row.heads,row.headDim].join('/')};
}

export function repeatedRuns(tree, expanded, selected, peer) {
  const runs = new Map(), fanout = new Map();
  for (const n of tree.leaves) for (const from of n.reads) fanout.set(from,(fanout.get(from)||0)+1);
  let pending = [], previous, pivot;
  function combine(list) {
    if (list.length < 2) return;
    const first = list[0], last = list.at(-1);
    const {stack,index} = repetition(last);
    const end = index + (stack==='t5' ? 0 : 1), start = end - list.length + 1;
    const ids = list.map(n=>n.id);
    const label = names[stack] + ' ' + start + '–' + end;
    const run = {
      ...first, group:true, children:ids, last:last.last, run:{stack,start,end}, label,
      value: '× ' + ids.length + ' · ' + (stack==='step' ? first.value : '逐层传递'),
      detail: label + ' 依次执行相同结构。点按选择其中一次执行，时间轴保留每个位置。',
      path: undefined, unit:undefined, jump:undefined,
    };
    for (const id of ids) runs.set(id,run);
  }
  function flush() {
    // An explicit transfer needs both of its exact endpoints. Recombine
    // the surrounding pieces when the reader selects another operation.
    let start=0;
    if (pending.length>1) for (let i=0;i<pending.length;i++) {
      if (pending[i].id!==selected && pending[i].id!==peer) continue;
      pivot=selected;
      combine(pending.slice(start,i));
      start=i+1;
    }
    combine(start ? pending.slice(start) : pending);
    pending = [];
    previous = undefined;
  }
  for (const n of tree.leaves) {
    const part = repetition(n);
    // A tapped result (DeepStack, h[50], …) needs its own port even when
    // all of its neighbours implement the same function.
    if (!part || fanout.get(n.id)>1 ||
        n.parents.some(id=>!expanded.has(id)) ||
        (n.jump && tree.records.get(n.parents.at(-1))?.children.at(-1)===n.id)) {
      flush();
      continue;
    }
    if (previous && (previous.stack!==part.stack || previous.rule!==part.rule ||
        previous.index+1!==part.index || n.reads[0]!==pending.at(-1).id ||
        n.reads.slice(1).join('/')!==pending.at(-1).reads.slice(1).join('/'))) flush();
    pending.push(n);
    previous = part;
  }
  flush();
  return {runs,pivot};
}
