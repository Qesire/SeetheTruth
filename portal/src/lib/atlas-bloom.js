import { layerWeights } from './atlas-math.js';
import { schedule } from './atlas-bloom-order.js';
import { BLOOM_MS } from './atlas-zoom.js';

export const levels = ['ops','math','continuity','stack','source'];
export const sequence = ['stack','continuity','math','ops','source'].map(k=>levels.indexOf(k));
export const centre = n=>n.y+n.height/2;
export const mix = (a,b,t)=>a+(b-a)*t;
export const clamp = (x,a,b)=>Math.max(a,Math.min(b,x));
export function ease(a,b,x) {
  const t=clamp((x-a)/(b-a),0,1);
  return t*t*(3-2*t);
}

export function depthAt(z) {
  const w=layerWeights(z);
  const d=w.continuity+2*w.math+3*w.ops+4*w.source;
  const level=sequence.indexOf(levels.indexOf(w.level));
  // The two ends of a crossover are stable, interactive poses. Reserve
  // the middle for the continuous travel between the two hit geometries.
  return level+(d-level)*(d<level ? .36 : .44);
}

// In time, spend most of a detent actually opening the bubbles. In zoom
// space, retain a useful range on either side for the two resting views.
const depthStops=[0,.22,.82,1],timeStops=[0,.10,.9,1];
function convert(value,from,to) {
  const i=Math.floor(value),f=value-i;
  const k=f<from[1]?0:f<from[2]?1:2;
  return i+mix(to[k],to[k+1],(f-from[k])/(from[k+1]-from[k]));
}
export function interpolateDepth(a,b,t) {
  return convert(mix(convert(a,depthStops,timeStops),convert(b,depthStops,timeStops),t),timeStops,depthStops);
}

// Slow down only the actual transfer of ownership. A reversal travels
// the unconsumed part of the same path, not another two-second animation.
export function travelTime(a,b) {
  const low=Math.min(a,b), high=Math.max(a,b);
  let crossing=0;
  for(let i=Math.floor(low);i<=Math.floor(high);i++) {
    crossing+=Math.max(0,Math.min(high,i+.82)-Math.max(low,i+.22));
  }
  return Math.max(150+Math.min(1,high-low)*120,BLOOM_MS*Math.min(1,crossing/.6));
}

const name = ({from,to})=>from+'/'+to;
const operation = n=>n.origin || n.focus || n.op || n.members?.[0] || n.id;

// Views are overlapping quotients of the execution, not an ordinal tree.
// Choose the containing call by its actual operands. A neighbouring layer
// is represented by a folded call on either side of the current layer.
function host(tree,outer,n) {
  const op=tree.records.get(operation(n));
  if (outer.kind==='stack') {
    // A neighbouring layer has the same operation names but a different
    // clock range. Its owner here is the compressed prefix or suffix.
    const range=n.index!==op.first && tree.leaves.find(p=>p.jump && p.first<=n.index && n.index<=p.last);
    return outer.locate(range||op);
  }
  if (outer.kind==='continuity') return outer.locate(op);
  const id=outer.owner.get(op.id);
  return outer.nodes.get(id);
}

// A screen point is kept as a fraction of the *body*, not the nearest
// caption. Fit all siblings by one similarity, even when the chosen child
// is near an outer edge. This preserves parallel offsets and pin spacings.
export function pack(parent, children, pivot, fx=0, fy=0, px=fx, py=fy) {
  let l=Infinity,r=-Infinity,t=Infinity,b=-Infinity;
  for (const n of children) {
    l=Math.min(l,n.x-n.width/2);
    r=Math.max(r,n.x+n.width/2);
    t=Math.min(t,n.y);
    b=Math.max(b,n.y+n.height);
  }
  if (!pivot) fx=fy=px=py=0;
  const x=pivot ? pivot.x+pivot.width*fx : (l+r)/2;
  const y=pivot ? centre(pivot)+pivot.height*fy : (t+b)/2;
  const fit=(size,space)=>size>1e-7 ? Math.max(0,space)/size : Infinity;
  const ratio=.9*Math.min(fit(x-l,parent.width*(.5+px)),fit(r-x,parent.width*(.5-px)),
    fit(y-t,parent.height*(.5+py)),fit(b-y,parent.height*(.5-py)));
  return {l,r,t,b,ratio,dx:parent.x+px*parent.width-x*ratio,dy:centre(parent)+py*parent.height-y*ratio};
}

// Keep the title line free. The tiny diagram and the opening frame share
// these coordinates; the anisotropic fit relaxes to the actual aspect
// ratio as the boxes grow. In a full-size row the pins keep their pitch.
function previewBox(p,{l,r,t,b},compact) {
  const w=p.width*(compact?.72:.65),h=p.height*(compact?.31:.4);
  const sx=Math.min(w/(r-l),Math.max(h/(b-t)*1.55,Math.max(22,w*.46)/(r-l)));
  const sy=Math.min(h/(b-t),sx*1.7);
  const x=p.x,y=p.y+p.height*(compact?.786:.706);
  return {sx,sy,dx:x-(l+r)*sx/2,dy:y-(t+b)*sy/2,x,y};
}

function branches(outer,inner,items) {
  const existing=new Map(),trunks=new Map(),reads=new Map();
  for(const edge of outer.links) {
    const key=name(edge);
    existing.set(key,edge);
    for (const [a,b] of edge.reads||[]) reads.set(a+'/'+b,key);
  }
  const wires=new Map();
  for(const edge of inner.links) {
    const a=items.get(edge.from),b=items.get(edge.to);
    const direct=a.parent.id+'/'+b.parent.id;
    // When a collapsed child spans several families its first member
    // alone cannot identify the parent wire. Use the original read pair.
    const keys=new Set();
    for (const [from,to] of edge.reads||[]) {
      const key=reads.get(from+'/'+to);
      if(key) keys.add(key);
    }
    if(!edge.reads?.length || !reads.size) {
      if (existing.has(direct)) keys.add(direct);
      if(inner.kind==='source') {
        for(const from of a.n.members) for(const to of b.n.members) {
          const key=reads.get(from+'/'+to);
          if(key) keys.add(key);
        }
      }
    }
    const key=name(edge);
    const trunk=keys.has(direct)?direct:keys.values().next().value;
    const wire={key,a,b,trunk,keys,internal:a.parent===b.parent&&!trunk};
    wires.set(key,wire);
    for(const k of keys) {
      if(!trunks.has(k)) trunks.set(k,[]);
      trunks.get(k).push(key);
    }
  }
  return {wires,trunks};
}

// Several independent calls can share an operation row, while the code
// issues their instructions one after another. Fit those single calls on
// one time scale inside their individual parents. Otherwise a later input
// (V) can appear to come out of its earlier neighbour (K) during a split.
function sourceRows(items,child,fx,fy,px,py) {
  const rows=new Map();
  for(const item of items.values()) {
    if(item.n.origin || item.group.children.length!==1) continue;
    const rank=item.parent.rank;
    if(!rows.has(rank)) rows.set(rank,[]);
    rows.get(rank).push(item);
  }
  for(const row of rows.values()) {
    if(row.length<2) continue;
    row.sort((a,b)=>a.n.y-b.n.y);
    const first=row[0],last=row.at(-1);
    if(row.some((item,i)=>i && (row[i-1].n.rank+1!==item.n.rank ||
      centre(row[i-1].parent)>=centre(item.parent)))) continue;
    const focus=row.find(item=>item.n===child);
    const pivot=focus?centre(child)+child.height*fy:(centre(first.n)+centre(last.n))/2;
    const y=focus?centre(focus.parent)+focus.parent.height*py:(centre(first.parent)+centre(last.parent))/2;
    let scale=Infinity;
    for(const {n,parent,sy} of row) {
      scale=Math.min(scale,sy);
      if(n.y<pivot) scale=Math.min(scale,.9*(y-parent.y)/(pivot-n.y));
      if(n.y+n.height>pivot) scale=Math.min(scale,.9*(parent.y+parent.height-y)/(n.y+n.height-pivot));
    }
    if(!(scale>0)) continue;
    for(const item of row) {
      const {n,parent}=item;
      item.sy=scale;
      item.sx=Math.min(item.sx,scale*1.55);
      const cy=y+(centre(n)-pivot)*scale;
      const inset=n.height*scale/2;
      // A pointer on the very rim can push a neighbour past the far
      // side of its own parent. Keep that sibling inside its frame.
      item.y=item===focus?cy:clamp(cy,parent.y+inset,parent.y+parent.height-inset);
      item.x=parent.x+(item===focus?px*parent.width-fx*n.width*item.sx:0);
    }
  }
}

// Only layout-time data enters this table. Animation never runs a layout,
// measures SVG text or mutates the clock, ownership or the input graph.
export function correspondence(tree,outer,inner,{parent,child,fx=0,fy=0,px=fx,py=fy}={}) {
  const items=new Map(),groups=new Map();
  for (const n of inner.nodes.values()) {
    const sameCall=inner.kind==='source' && child && !child.origin && !n.origin && n.op===child.op;
    const p=parent && (child===n||sameCall) ? parent : host(tree,outer,n);
    if(!p) throw Error('没有找到展开前的位置 '+n.id);
    if(!groups.has(p.id)) groups.set(p.id,{parent:p,children:[]});
    const group=groups.get(p.id);
    group.children.push(n);
    items.set(n.id,{n,parent:p,group});
  }
  for (const group of groups.values()) {
    const p=group.parent;
    const same=group.children.length===1 && p.id===group.children[0].id && outer.kind===inner.kind;
    const fit=pack(p,group.children,p===parent?child:null,fx,fy,px,py);
    Object.assign(group,fit,{same});
    let seed;
    if(outer.kind!==inner.kind && group.children.length>1 &&
      !(inner.kind==='source' && group.children.every(n=>n.origin))) {
      const mini=group.preview=previewBox(p,fit,outer.kind==='continuity');
      // An off-centre pointer in the plain parent takes priority over
      // its preview. A click in the miniature already satisfies both.
      if(p!==parent || !child ||
        Math.abs(mini.dx+mini.sx*(child.x+fx*child.width)-p.x-px*p.width)<.01 &&
        Math.abs(mini.dy+mini.sy*(centre(child)+fy*child.height)-centre(p)-py*p.height)<.01) seed=mini;
    }
    for(const n of group.children) {
      const item=items.get(n.id);
      item.sx=same?p.width/n.width:seed?.sx??fit.ratio;
      item.sy=same?p.height/n.height:seed?.sy??fit.ratio;
      item.x=same?p.x:n.x*item.sx+(seed||fit).dx;
      item.y=same?centre(p):centre(n)*item.sy+(seed||fit).dy;
    }
  }
  if(inner.kind==='source') sourceRows(items,child,fx,fy,px,py);
  const routes=branches(outer,inner,items);
  schedule(items,routes.wires,child);
  return {items,groups,...routes};
}

export function place(item,a,b,t) {
  const {n}=item;
  return {
    x:mix(a.x+item.x*a.s,b.x+n.x*b.s,t),
    y:mix(a.y+item.y*a.s,b.y+centre(n)*b.s,t),
    sx:mix(a.s*item.sx,b.s,t),sy:mix(a.s*item.sy,b.s,t),
  };
}

// An anchor in a gap keeps its signed displacement. Inside a body the same
// dimensionless point stays fixed when a broad block becomes a narrow leaf.
export function fraction(lock,i) {
  return lock.mini && sequence.indexOf(i)>sequence.indexOf(lock.start)?lock.mini:lock;
}

export function localPoint(lock,i) {
  const node=lock.nodes[i];
  const {fx,fy}=fraction(lock,i);
  return lock.points?.[i] || {
    x:node.x+(lock.inside?node.width*fx:lock.dx),
    y:centre(node)+(lock.inside?node.height*fy:lock.dy),
  };
}

export function pose(lock,i,layer,extent,scale) {
  const {width,height}=extent;
  const w=layer.width*scale,h=layer.height*scale;
  const left=Math.max(0,(width-w)/2);
  if (!lock) return {x:left,y:0,s:scale};
  const p=localPoint(lock,i);
  const x=lock.x-p.x*scale,y=lock.y-p.y*scale;
  if (lock.precise) return {x,y,s:scale};
  return {x:clamp(x,Math.min(0,width-w),left),y:clamp(y,Math.min(0,height-h),0),s:scale};
}

// Fractional origin and integer scroll are independent. A fitted sheet
// can need space on either side to keep a point on its edge stationary.
export function paper(view,layer,{width,height,outerWidth=width}) {
  const left=Math.max(0,Math.ceil(-view.x)),top=Math.max(0,Math.ceil(-view.y));
  // With stable gutters on both edges Chromium clamps horizontal scroll
  // against the border box, even though coordinates use clientWidth.
  return {left,top,width:Math.ceil(Math.max(left?outerWidth+left:width,view.x+left+layer.width*view.s)),
    height:Math.ceil(Math.max(height+top,view.y+top+layer.height*view.s))};
}
