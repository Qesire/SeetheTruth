// A signal keeps its colour and rhythm through a fan-out. The short repeated
// marks also make a long side rail readable without either endpoint on screen.
export const signals = {
  q: ['#1468aa', '', 'Q'],
  k: ['#a75412', '8 3', 'K'],
  v: ['#007966', '9 3 2 3', 'V'],
  state: ['#7d5196', '11 3', '状态'],
  control: ['#856122', '3 3', '条件'],
  rows: ['#277288', '10 3 2 3', '行'],
  video: ['#086950', '12 3', '视频'],
  audio: ['#7948aa', '5 3', '音频'],
  text: ['#a73d70', '2 3', '文字'],
  reference: ['#0d6179', '10 3 2 3', '给定画面'],
  modulate: ['#995428', '6 3 2 3', '调制'],
  phase: ['#176f80', '2 3', '旋转表'],
  bundle: ['#77546c', '11 3 3 3', '组合'],
  value: ['#476275', '', '传值'],
};

export function signalOf(n, spec, reads) {
  const origins=reads && [...new Set(reads.map(r=>r[0]))];
  const id = n.origin || (origins?.length===1 && origins[0]) || (n.members?.length===1 && n.members[0]) || n.op || n.id;
  if (spec.kind==='bundle' || /联合投影/.test(n.label)) return 'bundle';
  const key = /^(?:cross)?([qkv])(?:$|norm|heads|rope|Packed)/.exec(id)?.[1] ||
    /^(?:取出 |投影 |构造)?([QKV])(?:$|[^a-zA-Z])/.exec(n.label)?.[1]?.toLowerCase();
  if (key) return key;
  if (/^A ×/.test(spec.label) || /^(?:audio|anoise|arows|nextA|aout|mono)$/.test(id)) return 'audio';
  if (/^V ×/.test(spec.label) || /^(?:video|vnoise|vrows|nextV|vout|rgb)$/.test(id)) return 'video';
  if (/^R ×/.test(spec.label) || /^(?:reference|conditioning|image)$/.test(id)) return 'reference';
  if (/^(?:text|condition|refined|t526|lang49|prompt)$/.test(id)) return 'text';
  if (spec.kind==='phase' || /^(?:poswave|freqs)$/.test(id)) return 'phase';
  if (spec.kind==='bank' || /^(?:params|mod|affine|adaIndex)$/.test(id)) return 'modulate';
  if (/^(?:residual|after|next|noise|initial|gate|ffgate)/.test(id) || /残差|旧值|写回/.test(n.label)) return 'state';
  if (spec.kind==='control' || /grid|clock|freq|position|tags|mask|index|length/i.test(id) || /旋转表|索引|掩码|时间步|位置表/.test(n.label)) return 'control';
  if (spec.kind === 'heads' || /打包|换轴|拆头|重排|拼接/.test(n.label)) return 'rows';
  return 'value';
}

export function wireMarkers(uid) {
  return Object.entries(signals).map(([kind,[color]]) =>
    `<marker id="${uid}-${kind}" viewBox="0 0 9 8" refX="8" refY="4" markerWidth="9" markerHeight="8" markerUnits="userSpaceOnUse" orient="auto"><path d="M0 0 9 4 0 8 2 4Z" fill="${color}"/></marker>`).join('');
}

// Only the longest read of a shared trunk carries its beacons.
function beacons(wire, family, color) {
  if (!wire.spine || wire.send.tail !== wire.to) return '';
  return spineMarks(wire.spine,family,color);
}

// These outlines leave room for the direction mark below each symbol.
// The same shapes are reused on the three-layer view's carry rails.
const symbols={
  q:'m0-4a2 2 0 1 1 0 4a2 2 0 1 1 0-4Z',
  k:'m0-5l2.4 3-2.4 3-2.4-3Z',
  v:'m-2-4h4v4h-4Z',
  audio:'m-2.5-3v3m2.5-5v6m2.5-4v3',
  video:'m-2.5-5 5 3-5 3Z',
  text:'m-2.5-5h5m-5 2.7h5m-5 2.7h3.5',
  reference:'m-2.5-5h5v5h-5Z',
  phase:'m-2.7-2q1.35-5 2.7 0t2.7 0',
};
export function spineMarks(spine, family, color) {
  const {x, start, end}=spine;
  if (end-start<82) return '';
  const shape = symbols[family];
  let marks='';
  const count=Math.ceil((end-start)/166);
  for (let i=0;i<count;i++) {
    const y=start+(i+.5)*(end-start)/count;
    if (shape) marks+=`M${x} ${y.toFixed(1)}${shape}`;
    // An absolute move keeps the arrow independent of the preceding symbol.
    marks+=`M${x-2.35} ${(y+2).toFixed(1)}l2.35 3.5 2.35-3.5`;
  }
  return `<path data-direction="" d="${marks}" stroke="${color}" stroke-width="1.55" fill="#fffdf6" pointer-events="none"/>`;
}

export function strand({from,to,path,kind='value',color=signals[kind][0],dash=signals[kind][1],thickness=1.85,attrs='',arrow='',hint='',marks='',interactive}) {
  const id=from+'/'+to;
  const style=`stroke-linejoin="round" stroke-linecap="round" fill="none"`;
  // Keep the visual shaft and the wider pointer target separate. The latter
  // is in screen pixels, even while the atlas switches semantic zoom levels.
  return `<g data-wire="${id}" data-signal="${kind}" color="${color}" ${style}>`+
    `<path d="${path}" stroke="#fffdf6" stroke-width="${thickness+2.2}" opacity=".92" pointer-events="none"/>`+
    `<path data-shaft="" ${attrs} d="${path}" stroke="${color}" stroke-width="${thickness}"${dash?` stroke-dasharray="${dash}"`:''}${arrow}>${!interactive&&hint?`<title>${hint}</title>`:''}</path>`+
    marks+(interactive?`<path data-wire-hit="" d="${path}" stroke="transparent" stroke-width="14" vector-effect="non-scaling-stroke"/>`:'')+'</g>';
}

export function drawWire(wire,nodes,uid,interactive,hint,selected) {
  const {from,to,path,send}=wire;
  const kind=send.spec.slice?signalOf(nodes.get(to),send.spec):signalOf(nodes.get(from),send.spec,wire.reads);
  const color=signals[kind][0];
  const rail=wire.spine?` data-rail="${wire.spine.x} ${wire.spine.start} ${wire.spine.end}"`:'';
  return strand({from,to,path,kind,interactive,hint,
    thickness:selected?2.8:wire.direct?1.9:1.8,
    attrs:`data-read="${from}/${to}"${rail}`,arrow:` marker-end="url(#${uid}-${kind})"`,
    marks:beacons(wire,kind,color)});
}
