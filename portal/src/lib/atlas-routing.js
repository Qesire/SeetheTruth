// Each physical output is keyed by its leaf producers and the ordered axes,
// so a shared condition fans out once. Different outputs of a folded node
// get different lanes even if they have the same width.
import { wirePort } from './atlas-tensors.js';

const gap = 6, tooth = 2.5;
export function fingerSize(spec,scale) {
  const d=spec.width;
  const unit=d==null ? null : scale || (d<=128 ? 8 : d<=1024 ? 64 : d<=16384 ? 512 : 2048);
  const count=unit ? d/unit : 0;
  const span=unit ? count*tooth : 10;
  return {unit,count,span,width:span+5};
}

// One ruler for the complete call site, including every fan-in. Choose the
// finest power-of-two pitch whose housings and gaps fit both edges. Do not
// change pitch at a split: a 3d output must span exactly three d contacts.
export function siteScale(view) {
  let minUnit=0;
  for (const n of view.nodes.values()) {
    const widths=n.inputs.map(id=>view.nodes.get(id).spec?.width);
    const numeric=widths.filter(Boolean);
    const fixed=5*widths.length+10*(widths.length-numeric.length)+gap*Math.max(0,widths.length-1);
    if (numeric.length) {
      const room=n.width-42-fixed;
      if (room<=0) throw Error('接口间距不足 '+n.id);
      minUnit=Math.max(minUnit,numeric.reduce((s,d)=>s+d,0)*tooth/room);
    }
    if (n.outputs.length && n.spec?.width) {
      const sections=view.nodes.get(n.outputs[0])?.slice?n.outputs.length:1;
      minUnit=Math.max(minUnit,n.spec.width*tooth/(n.width-42-5*sections));
    }
  }
  return minUnit ? 2**Math.max(0,Math.ceil(Math.log2(minUnit))) : null;
}

// Variable widths, exact centre anchors. Two parallel reads cannot land on
// top of one another, even in the small drawing of a six-input sampler.
function place(n, ports, output) {
  const list=[...ports].sort((a,b)=>a.sort-b.sort);
  if (!list.length) return;
  const sum=list.reduce((s,p)=>s+p.size.width,0);
  const usable=n.width-42;
  const segmented=output && list.every(p=>p.spec.slice);
  const space=list.length>1&&!segmented ? Math.min(23,(usable-sum)/(list.length-1)) : 0;
  if (sum>usable || !segmented && list.length>1 && space<gap-1e-6) throw Error('接口宽度不足 '+n.id+' '+(sum+gap*(list.length-1))+' / '+usable);
  let x=n.x-(sum+(list.length-1)*space)/2;
  for (const p of list) {
    p.x=x+p.size.width/2;
    p.y=output ? n.y+n.height : n.y;
    p.output=output;
    p.node=n.id;
    x+=p.size.width+space;
  }
}

// Allocate a trunk only over the lifetime of one physical output. A lane
// between branches is usable iff it clears every intervening silhouette.
// Start with the most constrained spans, so a short hop never displaces
// a request-wide condition to the rim of the page.
function occupy(trunks,rows,width,gutter) {
  const mid=(width+gutter)/2;
  const used=[];
  const inset=20;
  for (const t of trunks) {
    const blocks=rows.slice(t.first+1,t.last).flat()
      .map(n=>[n.x-n.width/2,n.x+n.width/2]).sort((a,b)=>a[0]-b[0]);
    const merged=[];
    for (const [a,b] of blocks) {
      const p=merged.at(-1);
      if (p && a<=p[1]) p[1]=Math.max(b,p[1]);
      else merged.push([a,b]);
    }
    t.blocks=merged;
    t.cover=merged.reduce((s,[a,b])=>s+b-a,0);
  }
  // Among equally constrained spans, route the off-centre sources first.
  // Keeping the left and right inputs on their own sides avoids a crossing
  // at both ends of the body.
  trunks.sort((a,b)=>b.cover-a.cover || Math.abs(b.node.x-mid)-Math.abs(a.node.x-mid) ||
    (b.last-b.first)-(a.last-a.first) || a.first-b.first);
  function tryLayout(clear,pitch) {
    used.length=0;
    for(const t of trunks) {
      const live=used.filter(r=>r.first<t.last && t.first<r.last);
      const xs=live.map(r=>r.port.bus.rail);
      const target=t.targets.reduce((s,n)=>s+n.x,0)/t.targets.length;
      const ideal=t.node.x*.55+target*.45;
      const side=ideal===mid ? Number(xs.filter(x=>x<mid).length>xs.length/2) : Number(ideal>mid);
      const forbidden=t.blocks.map(([a,b])=>[a-clear,b+clear]);
      for(const x of xs) forbidden.push([x-pitch,x+pitch]);
      forbidden.sort((a,b)=>a[0]-b[0]);
      let left=gutter+inset, right=width-inset, best=Infinity, rail;
      const consider=limit=>{
        if (limit<left) return;
        const room=limit-left;
        // Occupying the middle of a two-track gap would waste both slots.
        const x=room>=pitch && room<2*pitch ?
          (ideal<(left+limit)/2?left:limit) : Math.max(left,Math.min(limit,ideal));
        const rim=Math.min(x-gutter,width-x);
        const cost=Math.abs(x-ideal)+Math.max(0,46-rim)*1.7+
          (Number(x>mid)!==side?6:0);
        if(cost<best) { rail=x; best=cost; }
      };
      for(const [a,b] of forbidden) {
        if (a>right) break;
        consider(a);
        left=Math.max(left,b);
      }
      consider(right);
      if (rail==null) return false;
      const occupied=new Set(live.map(r=>r.port.bus.lane));
      let lane=0;
      while(occupied.has(lane)) lane++;
      t.port.bus={side:Number(rail>mid),lane,rail};
      used.push(t);
    }
    return true;
  }
  // Repack the whole set rather than squeezing a late arrival between two
  // established rails. The central channels can hold two trunks at 12 / 8
  // units of pitch. Leave at least eight units around every silhouette.
  for(const [clear,pitch] of [[12,14],[10,12],[10,10],[9,9],[8,8],[8,7],[8,6],[8,5]]) {
    if(tryLayout(clear,pitch)) return;
  }
  throw Error('没有可用的走线空隙 '+trunks[used.length].node.id);
}

export function route(tree,view,width,gutter,resolve=wirePort) {
  const trunks=[], mid=(width+gutter)/2;
  const ports=new Map([...view.nodes.keys()].map(id=>[id,{inputs:[],outputs:new Map()}]));
  const wires=view.links.map(link=>{
    const {id,spec}=resolve(tree,link);
    const outputs=ports.get(link.from).outputs;
    const to=view.nodes.get(link.to), from=view.nodes.get(link.from);
    const size=fingerSize(spec,view.pinUnit);
    if (!outputs.has(id)) outputs.set(id,{spec,size,links:[]});
    const send=outputs.get(id);
    const receive={spec,size,links:[link]};
    const wire={...link,send,receive,direct:to.rank===from.rank+1};
    send.links.push(link);
    ports.get(link.to).inputs.push(receive);
    return wire;
  });

  for (const row of view.rows) for (const n of row) {
    // A collapsed entry may export several independent states. A join
    // such as SwiGLU also needs room for both wide inputs. Reserve the
    // contact span before routing, without changing the tensor pitch.
    if (row.length===1 && n.x===mid) {
      const {inputs,outputs}=ports.get(n.id);
      const needed=list=>list.reduce((w,p)=>w+p.size.width+gap,42-gap);
      const minimum=Math.ceil(Math.max(needed(inputs),needed([...outputs.values()])));
      n.width=Math.max(n.width,Math.min(width-gutter-96,minimum));
    }
    for (const p of ports.get(n.id).outputs.values()) {
      const targets=p.links.map(link=>view.nodes.get(link.to));
      const distant=targets.filter(t=>t.rank>n.rank+1);
      if (distant.length) {
        const last=Math.max(...distant.map(t=>t.rank));
        p.tail=distant.find(t=>t.rank===last).id;
        trunks.push({node:n,first:n.rank,last,port:p,targets:distant});
      }
      const direct=targets.filter(t=>t.rank===n.rank+1);
      if(direct.length) p.sort=direct.reduce((s,t)=>s+t.x,0)/direct.length;
    }
  }
  occupy(trunks,view.rows,width,gutter);
  for (const n of view.nodes.values()) {
    for(const p of ports.get(n.id).outputs.values()) p.sort??=p.bus.rail;
    place(n,ports.get(n.id).outputs.values(),true);
  }
  for (const wire of wires) wire.receive.sort=wire.direct?wire.send.x:wire.send.bus.rail;
  for (const n of view.nodes.values()) place(n,ports.get(n.id).inputs,false);

  // Staggered siblings still occupy a single band. Escape the tallest
  // sibling before crossing a lane, and turn above the earliest receiver.
  const bands=view.rows.map(row=>({
    top:Math.min(...row.map(n=>n.y))-8,
    bottom:Math.max(...row.map(n=>n.y+n.height))+7,
  }));
  for (const wire of wires) {
    const {send,receive}=wire;
    const x=send.x, u=receive.x, y=send.y+7, v=receive.y-8;
    const r=view.nodes.get(wire.from).rank, s0=view.nodes.get(wire.to).rank;
    const leave=bands[r].bottom, arrive=bands[s0].top;
    if (wire.direct) {
      const centre=leave+(arrive-leave)*.52;
      wire.path=`M${x} ${y}V${leave}C${x} ${centre} ${u} ${centre} ${u} ${arrive}V${v}`;
    } else {
      const {rail,lane}=send.bus;
      const turn=(a,b,lo,hi,outgoing)=>{
        const room=hi-lo;
        const y=lo+room*(.25+(lane%3)*.14+(outgoing?0:.12));
        // An interior trunk can enter and leave on opposite sides. Limit
        // the radius at a near-aligned pin instead of drawing a backwards U.
        const r=Math.min(4,Math.abs(b-a)/2,y-lo,hi-y);
        const dx=Math.sign(b-a)*r;
        return {start:y-r,end:y+r,d:`V${y-r}q0 ${r} ${dx} ${r}H${b-dx}q${dx} 0 ${dx} ${r}`};
      };
      const out=turn(x,rail,leave,bands[r+1].top,true);
      const into=turn(rail,u,bands[s0-1].bottom,arrive,false);
      wire.spine={x:rail,start:out.end,end:into.start};
      wire.path=`M${x} ${y}${out.d}${into.d}V${v}`;
    }
  }
  const contacts=[...ports.values()].flatMap(p=>[...p.inputs,...p.outputs.values()]);
  return {wires,contacts};
}

// Gold span encodes the last feature width (heads flattened for length).
// The key on the left distinguishes short channels / intermediate / wide.
// A split housing identifies a head axis. Symbolic operands have no teeth.
export function drawFinger(p, hint, interactive) {
  const {spec,size:{unit,count,width,span},output}=p;
  const x=-width/2, a=span/2;
  const link=p.links[0];
  const range=spec.slice?` data-slice="${spec.slice.start}/${spec.slice.end}"`:'';
  const attr=`data-contact="${output?'out':'in'}" data-socket="${p.node}" data-plug="${link.from}/${link.to}"${range}`;
  const place=`transform="translate(${p.x} ${p.y}) scale(1 ${output?1:-1})"`;
  let marks='';
  if (unit) {
    for(let i=0;i<count;i++) {
      const dx=Math.min(1,count-i)*tooth;
      const inset=Math.min(.31,dx*.15);
      marks+=`M${-a+i*tooth+inset} 1.15h${dx-2*inset}v4.9h${-(dx-2*inset)}Z`;
    }
  } else if (spec.kind==='pairs') {
    marks='M-5 1h3v2h-3zM-1.5 1h3v2h-3zM2 1h3v2h-3zM-5 4h3v2h-3zM-1.5 4h3v2h-3zM2 4h3v2h-3z';
  } else if (spec.kind==='bundle') marks='M-5 1h10v1.3H-5zM-5 3h10v1.3H-5zM-5 5h10v1.3H-5z';
  else marks='M-5 3h10v1.3H-5z';
  const key=unit && unit<=16?'v2h1.3v2h-1.3v3':unit && unit<=128?'v4h1.3v2h-1.3v1':unit>=1024?'v1h1.3v1.5h-1.3v2h1.3v1.5h-1.3v1':'v7';
  const base=spec.kind==='heads'? `H1l-1-2-1 2H${x}` : `H${x}`;
  const board=`M${x} 0${key}H${-x}V0Z`;
  const extra=spec.kind==='heads' ? `<path ${place} pointer-events="none" d="M${-x} 7${base}" stroke="#3b4c52" fill="none" stroke-width="1.45"/>` : '';
  const style=interactive ? `class="af-finger" data-plugs="${p.links.map(l=>l.from+'/'+l.to).join(' ')}"` : '';
  return `<path ${place} ${attr} ${style} data-spec="${spec.kind}" data-pin-width="${spec.width??''}" data-pin-unit="${unit??''}" d="${board}" fill="#364a55"><title>${hint}</title></path>` +
    `<path ${place} pointer-events="none" d="${marks}" fill="${unit?'#ffcf65':'#e3edea'}"/>` + extra;
}
