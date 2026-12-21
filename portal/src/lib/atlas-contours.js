// Exact boundary of a union of axis-aligned rectangles. Sweep through
// horizontal strips, cancelling internal edges. Disjoint pieces and holes
// stay separate: a convex hull would engulf unrelated branches.
const pair = ([x, y]) => x + ',' + y;
function intervals(rects, y) {
  const runs = rects.filter(r => r.y <= y && r.bottom > y).sort((a,b) => a.x - b.x);
  const result = [];
  for (const r of runs) {
    const prev = result.at(-1);
    if (prev && prev[1] >= r.x) prev[1] = Math.max(prev[1], r.right);
    else result.push([r.x, r.right]);
  }
  return result;
}

export function boundaryLoops(rects) {
  const edges = new Map();
  const edge = (a, b) => {
    const key = pair(a);
    if (!edges.has(key)) edges.set(key, []);
    edges.get(key).push([a, b]);
  };
  const ys = [...new Set(rects.flatMap(r => [r.y, r.bottom]))].sort((a,b) => a-b);
  let prev = [];
  for (const [i, y] of ys.entries()) {
    const row = intervals(rects, y);
    const xs = [...new Set([...prev.flat(), ...row.flat()])].sort((a,b) => a-b);
    for (let j = 0; j+1 < xs.length; j++) {
      const x = xs[j], right = xs[j+1];
      const contains = ([a,b]) => a <= x && x < b;
      const above = prev.some(contains), below = row.some(contains);
      if (above !== below) edge([below ? x : right, y], [below ? right : x, y]);
    }
    for (const [x,right] of row) {
      edge([x,ys[i+1]], [x,y]);
      edge([right,y], [right,ys[i+1]]);
    }
    prev = row;
  }
  const loops = [];
  while (edges.size) {
    const start = edges.keys().next().value;
    let cursor = start;
    const pts = [];
    do {
      const outgoing = edges.get(cursor);
      if (!outgoing?.length) throw Error('闭包轮廓未连接');
      let index = 0;
      // Keep the interior on the right when two regions touch at a corner.
      if (outgoing.length > 1 && pts.length) {
        const [x,y] = pts.at(-1);
        const right = outgoing.findIndex(([[a,b],[c,d]]) => (a-x)*(d-b) - (b-y)*(c-a) > 0);
        if (right >= 0) index = right;
      }
      const [[a,b]] = outgoing.splice(index,1);
      if (!outgoing.length) edges.delete(cursor);
      pts.push(a);
      cursor = pair(b);
    } while (cursor !== start);
    loops.push(pts.filter(([x,y],i) => {
      const a = pts.at(i-1), b = pts[(i+1) % pts.length];
      return !(a[0] === x && b[0] === x || a[1] === y && b[1] === y);
    }));
  }
  return loops;
}

export function roundLoop(loop, radius = 16) {
  const near = ([x,y], [u,v]) => {
    const t = Math.min(.49, radius / Math.hypot(x-u, y-v));
    return [+(x+(u-x)*t).toFixed(2), +(y+(v-y)*t).toFixed(2)];
  };
  return loop.map((p,i) => {
    const from = near(p,loop.at(i-1)), to = near(p,loop[(i+1)%loop.length]);
    return (i ? 'L' : 'M') + pair(from) + 'Q' + pair(p) + ' ' + pair(to);
  }).join('') + 'Z';
}

const margins = { layer: 18, module: 14.5, video: 11, audio: 8, text: 5, reference: 2.25 };
const margin = item => item.secondary ? 21 : margins[item.axis === 'role' ? item.key : item.axis];

// Join only adjacent occupied rows. A hidden branch remains a gap. The
// border grows in the inter-row channel, never across a non-member card.
export function enclosure(view, item) {
  const pad = margin(item);
  const rects = [], full = [], partial = [];
  let previous = [], section;
  for (const row of view.rows) {
    const spans = [];
    let cursor;
    for (const node of row) {
      const count = node.members.reduce((c, id) => c + Number(item.members.has(id)), 0);
      if (!count) { cursor = null; continue; }
      if (count < node.members.length || node.members.some(id => item.partialRanges.includes(id))) partial.push(node.id);
      else full.push(node.id);
      const left = node.x - node.width/2 - pad;
      const right = node.x + node.width/2 + pad;
      if (!cursor) {
        cursor = { x:left, right, y:node.y-pad, bottom:node.y+node.height+pad };
        rects.push(cursor);
        spans.push(cursor);
      } else {
        cursor.right = right;
        cursor.y = Math.min(cursor.y,node.y-pad);
        cursor.bottom = Math.max(cursor.bottom,node.y+node.height+pad);
      }
    }
    if (row[0].section === section) for (const a of previous) for (const b of spans) {
      const x = Math.max(a.x,b.x), right = Math.min(a.right,b.right);
      if (right - x < 8 || a.bottom >= b.y) continue;
      rects.push({ x, right, y:a.bottom, bottom:b.y });
    }
    previous = spans;
    section = row[0].section;
  }
  const loops = boundaryLoops(rects);
  const d = loops.map(loop => roundLoop(loop, 13+pad*.62)).join('');
  return { d, full, partial, loops };
}

export function contourSVG(view, item) {
  const { d, full, partial } = enclosure(view, item);
  if (!d) return '';
  const title = item.title + ' · ' + item.members.size + ' 个操作或折叠范围' +
    (partial.length ? '，有 ' + partial.length + ' 个气泡仅部分属于此范围' : '');
  const markers = partial.map(id => {
    const node = view.nodes.get(id);
    const x = node.x + node.width * .27;
    const y = node.y - margin(item);
    return `<circle data-partial="${id}" cx="${x}" cy="${y}" r="2.3" fill="${item.color}" stroke="#fff" stroke-width=".7"/>`;
  }).join('');
  return `<path data-enclosure="${item.key}" data-axis="${item.axis}" data-complete="${full.length}" data-partial-count="${partial.length}"
    d="${d}" fill-rule="evenodd" fill="${item.color}" fill-opacity="${item.axis === 'role' ? .016 : .029}" stroke="${item.color}"
    stroke-width="${item.axis === 'layer' ? 2.1 : 1.7}" stroke-opacity=".83" stroke-linejoin="round" ${item.dash ? `stroke-dasharray="${item.dash}"` : ''}><title>${title}</title></path>` + markers;
}
