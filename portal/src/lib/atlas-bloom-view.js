import { centre, correspondence, ease, mix, place } from './atlas-bloom.js';
import { slots, startPath, drawPath, channel, shiftRail, releasePin } from './atlas-bloom-path.js';
import { normalized } from './atlas-bloom-order.js';

const ns='http://www.w3.org/2000/svg';
const round=x=>Math.round(x*1000)/1000;
const xAxis=layer=>layer.view.gutter?layer.view.gutter-11:66;
export function add(host,tag,attrs={}) {
  const node=document.createElementNS(ns,tag);
  for(const [k,v] of Object.entries(attrs)) node.setAttribute(k,v);
  host.append(node);
  return node;
}

function glyph(host,inner,item) {
  const {n,parent}=item;
  const source=inner.buttons.get(n.id);
  const color=source.getAttribute('color')||'var(--flow)';
  const g=add(host,'g',{'data-bloom-node':n.id,'data-parent':parent.id,color});
  // Copies are paint only. No duplicate hit boxes, keyboard targets, ids
  // or live regions. Reuse the real outline, caption and tensor fingers.
  const body=add(g,'g',{transform:inner.view.gutter?
    `translate(${inner.view.gutter-n.x} ${-centre(n)})`:`translate(0 ${-n.height/2})`});
  for (const el of source.children) {
    if(el.localName!=='title' && !el.hasAttribute('data-sprout')) body.append(el.cloneNode(true));
  }
  if(source===inner.pressed) {
    body.setAttribute('data-chosen','');
    if(inner.view.kind==='math') body.setAttribute('data-icon','');
  }
  if(item.terminal) body.dataset.lit=item.terminal;
  const pins=inner.contacts.get(n.id);
  if(pins?.length) {
    const group=add(g,'g',{transform:`translate(${-n.x} ${-centre(n)})`});
    for (const pin of pins) {
      const at=pin.getAttribute('transform');
      for(let el=pin;el && el.getAttribute('transform')===at;el=el.nextElementSibling) {
        const path=add(group,'path');
        for(const attr of ['d','transform','fill','stroke','stroke-width']) {
          if(el.hasAttribute(attr)) path.setAttribute(attr,el.getAttribute(attr));
        }
      }
    }
  }
  return g;
}

function drawBoundary(host,outer,g,a,b,u,extent) {
  if(g.same || g.children.length<2) return;
  const p=g.parent;
  const x=mix(a.x+(p.x-p.width/2)*a.s,b.x+g.l*b.s-5,u);
  const y=mix(a.y+p.y*a.s,b.y+g.t*b.s-5,u);
  const width=mix(p.width*a.s,(g.r-g.l)*b.s+10,u);
  const height=mix(p.height*a.s,(g.b-g.t)*b.s+10,u);
  if(x>extent.width||y>extent.height||x+width<0||y+height<0) {
    if(g.el) g.el.style.display='none';
    return;
  }
  const color=outer.buttons.get(p.id).getAttribute('color')||'#38656b';
  const el=g.el??=add(host,'rect',{'data-envelope':p.id,fill:color,stroke:color,rx:13});
  el.style.display='';
  el.setAttribute('x',round(x)); el.setAttribute('y',round(y));
  el.setAttribute('width',round(width)); el.setAttribute('height',round(height));
}

function path({lines,foreground,focus,inner,defs,markers},wire,hot) {
  const {key,trunk}=wire;
  const edge=inner.wires.get(key);
  const picked=key===focus && !wire.merge;
  const g=add(picked?foreground:lines,'g',{'data-bloom-wire':key,'data-trunk':trunk||'','data-signal':edge.g.dataset.signal});
  if(picked) g.setAttribute('data-bloom-focus','');
  if(wire.merge) g.setAttribute('data-merge','');
  const halo=add(g,'path',{stroke:'#fffdf6','stroke-width':hot?5.6:3.4});
  const color=hot && !picked?'var(--flow)':edge.shaft.getAttribute('stroke');
  const shaft=add(g,'path',{stroke:color,'stroke-width':picked?3.35:hot?2.7:1.6});
  if(edge.shaft.hasAttribute('stroke-dasharray')) shaft.setAttribute('stroke-dasharray',edge.shaft.getAttribute('stroke-dasharray'));
  const signal=picked?'picked':hot?'focus':edge.g.dataset.signal;
  const id=inner.prefix+'-bloom-head-'+signal;
  if(!markers.has(id)) {
    markers.add(id);
    const head=add(defs,'marker',{id,markerWidth:7,markerHeight:6,markerUnits:'userSpaceOnUse',
      refX:6.5,refY:3,orient:'auto'});
    add(head,'path',{d:'M0 0 7 3 0 6 1.6 3Z',fill:color});
  }
  return {g,halo,shaft,id};
}

function paintWire(scene,wire,a,b,t,u) {
  const {outer,inner,extent,focus,items}=scene;
  const {key,trunk}=wire;
  const begin=wire.a.pos,end=wire.b.pos;
  const hot=focus ? key===focus : inner.paths.get(key)?.hasAttribute('data-tracing');
  const visible=!(Math.min(begin.y,end.y)>extent.height+100 || Math.max(begin.y,end.y)<-100);
  if(!visible) {
    if(wire.el) wire.el.g.style.display='none';
    return;
  }
  const to=wire.to??=slots(inner,key);
  const from=wire.from??=startPath(wire,to,slots(outer,trunk));
  const {g,halo,shaft,id}=wire.el??=path(scene,wire,hot);
  // Internal links have no external read. They emerge only after their
  // producer and receiver separate, never as a backwards dependency.
  const gap=end.y-end.sy*wire.b.n.height/2-begin.y-begin.sy*wire.a.n.height/2;
  const separated=inner.view.kind==='continuity'?1:ease(0,4,gap);
  const shrink=wire.merge?1-ease(.58,.9,t):1;
  // When a module is opened by hand the previous operation SVG has
  // already retired. Its surviving trunks should never blink off.
  const inherited=outer.view.kind===inner.view.kind ? 1 : ease(0,.2,t);
  const opacity=shrink*Math.min(wire.a.clear,wire.b.clear)*(trunk?inherited:separated*ease(.06,.38,t));
  g.style.display=opacity?'':'none';
  if(!opacity) return;
  const rail=inner.wires.get(key).shaft.dataset.rail;
  // A plain drop in a modality column has no horizontal arms to move.
  // Side rails (including carried inputs) can turn around other bubbles.
  if(rail && key!==focus && (inner.view.kind!=='continuity' || to[4][0]!==to[0][0] && to[4][0]!==to[8][6])) {
    wire.channel??=channel(items,rail,inner.view.gutter);
  }
  const shift=wire.channel?shiftRail(wire,a,b,u,scene.gutter):
    from.direct && key!==focus && !rail ? releasePin(from,a,u) : undefined;
  const d=drawPath(from,to,a,b,u,shift);
  const context=focus && !hot ? .31 : rail && !hot ? 1-.38*Math.sin(Math.PI*u) : 1;
  g.setAttribute('opacity',round(opacity*context));
  const arrow=gap>9 && t>.24;
  if(wire.arrow!==arrow) {
    if(arrow) shaft.setAttribute('marker-end','url(#'+id+')');
    else shaft.removeAttribute('marker-end');
    wire.arrow=arrow;
  }
  halo.setAttribute('d',d);
  shaft.setAttribute('d',d);
}

function band(layer) {
  const g=layer.svg.querySelector('[data-lifespan]');
  if(!g) return;
  return {x:+g.dataset.axis,start:+g.dataset.birthY,end:+g.dataset.lastY,index:g.dataset.birthAt,last:g.dataset.lastAt,
    hollow:g.querySelector('path[fill]:not([fill="none"])')?.getAttribute('fill')==='#faf9f3',
    gap:!!g.querySelector('path[stroke-dasharray]') || g.querySelector('path').getAttribute('d').includes('m-4'),
    external:g.dataset.external==='true',dots:Array.from(g.querySelectorAll('[data-use]'),el=>({
      key:el.dataset.useAt,y:+el.getAttribute('cy'),fill:el.getAttribute('fill'),
    }))};
}

// Major ticks have stable absolute identities. A sub-step marked # is
// local to a source site, so it travels with its expression. Respect //
// when the fine view still hides a range. Do not label time spent moving.
function ruler(host,outer,inner,map,extent) {
  const source=inner.view.kind==='source';
  const earlier=outer.view.scale?.ticks||[];
  const prior=new Map(earlier.map(t=>[t.at,t.y]));
  // A formerly hidden tick expands out of the interval in which it
  // lived. It must not travel through an older or a newer clock label.
  function locate(at) {
    if(prior.has(at)) return prior.get(at);
    const right=earlier.findIndex(t=>t.at>at);
    if(right<1) return;
    const a=earlier[right-1],b=earlier[right];
    return mix(a.y,b.y,(at-a.at)/(b.at-a.at));
  }
  const gaps=new Set(inner.view.scale?.breaks?.map(g=>g.to));
  const ticks=source?inner.view.rows.map(row=>({item:map.items.get(row[0].id),
    label:row[0].origin?'已备':'#'+row[0].tick})) :
    inner.view.scale.ticks.filter(t=>!t.minor).map(t=>({
      at:t.at,y:t.y,start:locate(t.at),known:prior.has(t.at),label:String(t.at+1),gap:gaps.has(t.at),
    }));
  const group=add(host,'g',{'data-bloom-axis':source?'local':'clock','font-size':12.5,
    'text-anchor':'end',fill:'#465d68'});
  const line=add(group,'path',{stroke:'#869ba1','stroke-width':1.3,fill:'none'});
  return (a,b,u,t)=>{
    const x=mix(a.x+xAxis(outer)*a.s,b.x+xAxis(inner)*b.s,u);
    group.setAttribute('transform',`translate(${round(x)} 0)`);
    group.setAttribute('opacity',source?ease(.22,.38,t):earlier.length?1:ease(.09,.28,t));
    let marks='',last=-Infinity,first=true;
    for(const tick of ticks) {
      const y=round(tick.item?tick.item.pos.y:tick.start==null?b.y+tick.y*b.s:
        mix(a.y+tick.start*a.s,b.y+tick.y*b.s,u));
      if(y< -30 || y>extent.height+30 || y-last<15 || (tick.item && !tick.item.clear)) {
        if(tick.el) tick.el.style.display='none';
        continue;
      }
      const el=tick.el??=add(group,'text',{x:-8,'data-clock-mark':tick.label});
      if(!el.firstChild) el.textContent=tick.label;
      el.style.display='';
      el.setAttribute('y',y+4);
      el.setAttribute('opacity',tick.item?tick.item.clear:tick.known?1:ease(.06,.48,u));
      if(first) marks='M0 '+(y-16);
      else if(tick.gap && y-last>34) {
        const mid=round((last+y)/2);
        marks+=`V${mid-7}m-5 5 10-8m-10 15 10-8M0 ${mid+7}`;
      }
      marks+=`V${y}m-4 0h11M0 ${y}`;
      last=y; first=false;
    }
    line.setAttribute('d',first?'':marks+'v16');
  };
}

// Only points with the same absolute clock index are interpolated. A
// source-site tick is local: external consumers continue beyond the site.
function lifetime(host,outer,inner,items) {
  const left=band(outer),right=band(inner);
  if(!right) return;
  const same=left?.index && left.index===right.index;
  // Several operations in one row can become consecutive instructions.
  // Their local marks follow the actual moving row, including rows whose
  // input was prepared outside this source site.
  const rows=inner.view.kind==='source'?new Map(Array.from(items.values(),i=>[centre(i.n),i])):null;
  if(rows) {
    const chosen=items.get(inner.pressed?.dataset.instruction);
    if(chosen) rows.set(centre(chosen.n),chosen);
  }
  const ink='#9b451c';
  const group=add(host,'g',{'data-bloom-life':right.index,'data-last-at':right.last,stroke:ink,fill:ink});
  if(same) host.setAttribute('data-same-life','');
  const span=add(group,'path',{'stroke-width':1.9,fill:'none'});
  if(left?.gap || right.gap) span.setAttribute('stroke-dasharray','4 3');
  const box=add(group,'rect',{width:7,height:7});
  const tail=right.external ? add(group,'path',{fill:'none','stroke-dasharray':'3 2','stroke-width':1.7}):null;
  const dots=right.dots.map(d=>({...d,prior:same && d.key && left.dots.find(p=>p.key===d.key),
    el:add(group,'circle',{r:3,'data-bloom-use':d.key,fill:d.fill})}));
  const past=same?left.dots.filter(p=>!dots.some(d=>d.prior===p)).map(p=>({...p,
    el:add(group,'circle',{r:3,'data-bloom-use':p.key,fill:p.fill})})):[];
  return (a,b,u)=>{
    const x=same?mix(a.x+left.x*a.s,b.x+right.x*b.s,u):b.x+right.x*b.s;
    const at=(p,q)=>mix(a.y+p*a.s,b.y+q*b.s,u);
    const follow=(y,base)=>{
      const row=rows?.get(y);
      return row?mix(base,row.pos.y,same?ease(0,.2,u):1):base;
    };
    const start=follow(right.start,same?at(left.start,right.start):b.y+b.s*right.start);
    const finish=same?at(left.end,right.end):b.y+b.s*right.end;
    const end=Math.max(start,right.dots.length?follow(right.end,finish):same?finish:start);
    group.setAttribute('transform',`translate(${round(x)} 0)`);
    group.setAttribute('opacity',same?1:ease(.1,.55,u));
    box.setAttribute('fill',(same && u<.5 ? left.hollow : right.hollow)?'#faf9f3':ink);
    box.setAttribute('x',-3.5); box.setAttribute('y',start-3.5);
    span.setAttribute('d',`M0 ${start}V${end}`);
    tail?.setAttribute('d',`M0 ${end+5}v14m-4-5 4 5 4-5`);
    const relative=(p,range)=>mix(start,end,(p.y-range.start)/(range.end-range.start||1));
    for(const d of dots) {
      const y=follow(d.y,d.prior?at(d.prior.y,d.y):relative(d,right));
      d.el.setAttribute('cy',Math.max(start,Math.min(end,y)));
      if(same && !d.prior) d.el.setAttribute('opacity',ease(.23,.76,u));
    }
    for(const p of past) {
      p.el.setAttribute('cy',relative(p,left));
      p.el.setAttribute('opacity',1-ease(.1,.6,u));
    }
  };
}

export function bloomView(box,outer,inner,extent,lock,focus) {
  const map=correspondence(inner.tree,outer.view,inner.view,focus);
  const svg=add(box,'svg',{class:'af-bloom','aria-hidden':true,inert:'',
    'data-from':outer.view.kind||'ops','data-to':inner.view.kind||'ops',
    'font-family':inner.svg.getAttribute('font-family')});
  function sizeViewport() {
    svg.setAttribute('width',extent.width);
    svg.setAttribute('height',extent.height);
    svg.style.transform=`translate(${lock.left}px, ${lock.top}px)`;
  }
  sizeViewport();
  const defs=add(svg,'defs');
  const art=add(svg,'g');
  const frames=add(art,'g',{'stroke-width':1.35,'fill-opacity':.056,'stroke-opacity':.65});
  const lines=add(art,'g',{fill:'none','stroke-linecap':'round','stroke-linejoin':'round'});
  const foreground=add(art,'g',{fill:'none','stroke-linecap':'round','stroke-linejoin':'round'});
  const selected=map.wires.get(focus?.wire);
  if(selected) {
    selected.a.terminal='from';
    selected.b.terminal='to';
  }
  const scene={lines,foreground,defs,markers:new Set(),outer,inner,extent,focus:selected?.key,items:map.items};
  const sharedClock=!!(outer.view.scale && inner.view.scale);
  svg.toggleAttribute('data-same-clock',sharedClock);
  const ticks=ruler(sharedClock?svg:art,outer,inner,map,extent);
  const bodies=add(art,'g');
  // One viewport-sized layer for the emerging siblings. The tracked body,
  // its ports, routes, ruler and lifetime remain sharp throughout.
  const emerging=add(bodies,'g',{'data-emerging':''});
  let lastBlur;
  // The matched lifespan replaces both originals until this SVG retires.
  // Keep it opaque during the final handoff to the interactive projection.
  const life=lifetime(svg,outer,inner,map.items);
  const paths=[];
  for(const wire of map.wires.values()) {
    if(wire.keys.has(focus?.trunk)) wire.trunk=focus.trunk;
    // An operation view can itself be folded across several mathematical
    // families. Draw the converging witnesses until their pins coincide.
    for(const trunk of wire.keys) if(trunk!==wire.trunk) paths.push({...wire,trunk,merge:true});
    paths.push(wire);
  }
  // A fold changes the operation projection itself. Its previous SVG has
  // already been retired. Keep just its parent silhouette, never a second
  // copy of the interactive operation tree.
  const prior=focus?.opening && glyph(svg,outer,{n:focus.parent,parent:focus.parent});
  function paint(a,b,t) {
    // Exact geometric endpoints leave room for ticks, contours and reading
    // marks to return without showing a second set of moving labels.
    const u=ease(.015,.9,t);
    const progress=normalized(a,b,u);
    const coarse=1-ease(0,.31,t),fine=ease(.9,1,t);
    svg.dataset.phase=round(t);
    const blur=Math.round(12*(1-ease(.04,.68,t)))/4;
    if(lastBlur!==blur) {
      emerging.style.filter=blur ? 'blur('+blur+'px)' : '';
      lastBlur=blur;
    }
    art.style.opacity=focus?.opening===false?1:1-fine;
    frames.style.opacity=round(ease(0,.16,t)*(1-ease(.51,.88,t)));
    bodies.style.setProperty('--label',round(ease(.16,.4,t)));
    for(const g of map.groups.values()) drawBoundary(frames,outer,g,a,b,u,extent);
    for(const item of map.items.values()) {
      const {n}=item;
      const {x,y,sx,sy}=item.pos=place(item,a,b,u);
      item.clear=item.after?ease(item.after,Math.min(1,item.after+.13),progress):1;
      const w=n.width*sx/2+8,h=n.height*sy/2+10;
      if(!item.clear || x-w>extent.width || y-h>extent.height || x+w<0 || y+h<0) {
        if(item.el) item.el.style.display='none';
        continue;
      }
      if(!item.el) {
        const fixed=item.group.same || item.terminal || inner.buttons.get(n.id)===inner.pressed;
        item.el=glyph(fixed?bodies:emerging,inner,item);
        if(item.group.same) item.el.style.setProperty('--label',1);
      }
      const el=item.el;
      el.style.display='';
      el.setAttribute('transform',`translate(${round(x)} ${round(y)}) scale(${sx} ${sy})`);
      el.setAttribute('opacity',round(item.clear*(item.group.same?1:ease(.04,.31,t))));
    }
    scene.gutter=mix(a.x+(xAxis(outer)+29)*a.s,b.x+(xAxis(inner)+29)*b.s,u);
    for(const wire of paths) paintWire(scene,wire,a,b,t,u);
    ticks(a,b,u,t);
    life?.(a,b,u);
    if(prior) {
      const n=focus.parent;
      prior.setAttribute('transform',`translate(${a.x+n.x*a.s} ${a.y+centre(n)*a.s}) scale(${a.s})`);
      prior.setAttribute('opacity',coarse);
    }
    return {coarse,fine};
  }
  return {svg,paint,outer,inner,lock,sizeViewport};
}
