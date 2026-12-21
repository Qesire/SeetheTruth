import { clipBox, bodyOf, previews } from './atlas-thumbnails.js';
import { spineMarks } from './atlas-wires.js';

const nodeSelector='[data-op],[data-math-node],[data-instruction],[data-journey],[data-stack-node],[data-node-id]';
const nodeId=el=>el?.dataset.op||el?.dataset.mathNode||el?.dataset.journey||el?.dataset.stackNode||el?.dataset.instruction||el?.dataset.nodeId;
const edgeSelector='[data-wire],[data-edge-id],[data-ribbon-wire]';
const keyOf=el=>el?.dataset.wire||el?.dataset.edgeId||el?.dataset.ribbonWire||el?.dataset.via;
const ns='http://www.w3.org/2000/svg';

// A pinned path is a deliberate annotation. Resolve it on the clean
// publication drawing, whose geometry can differ from the live SVG.
export function annotateWire(svg, pin) {
  if(!pin) return svg;
  const doc=new DOMParser().parseFromString(svg,'image/svg+xml');
  const groups=[...doc.querySelectorAll('[data-wire]')];
  const group=groups.find(el=>el.dataset.wire===pin.key);
  if(!group) return svg;
  const [from,to]=pin.key.split('/');
  const nodes=new Map([...doc.querySelectorAll(nodeSelector)].map(n=>[nodeId(n),n]));
  if(!nodes.has(from) || !nodes.has(to)) return svg;
  for(const el of groups) if(el!==group) el.setAttribute('opacity','.26');
  if(groups.at(-1)!==group) groups.at(-1).after(group);
  group.dataset.lit='wire';
  const shaft=group.querySelector('[data-shaft]');
  group.firstElementChild.setAttribute('stroke-width','6.8');
  shaft.setAttribute('stroke-width','3.35');
  if(shaft.hasAttribute('stroke-dasharray')) shaft.setAttribute('stroke-linecap','butt');
  if(shaft.dataset.rail && !group.querySelector('[data-direction]')) {
    const [x,start,end]=shaft.dataset.rail.split(' ').map(Number);
    group.insertAdjacentHTML('beforeend',spineMarks({x,start,end},group.dataset.signal,shaft.getAttribute('stroke')));
  }
  for(const [id,side,ink] of [[from,'from','#a54b0e'],[to,'to','#056e87']]) {
    const node=nodes.get(id), body=bodyOf(node);
    node.dataset.lit=side;
    body.setAttribute('stroke',ink);
    body.setAttribute('stroke-width','3.1');
    body.setAttribute('stroke-opacity','1');
    body.setAttribute('stroke-dasharray',side==='from'?'9 3':'none');
  }
  const meta=doc.querySelector('metadata');
  meta.textContent=JSON.stringify({...JSON.parse(meta.textContent),highlight:{from,to,signal:group.dataset.signal}});
  doc.querySelector('desc').textContent+=' 橙色虚框为高亮线的起点，青色实框为终点。';
  return new XMLSerializer().serializeToString(doc.documentElement);
}

export function indexWires(layer, relations) {
  const wires=new Map(), adjacent=new Map(), contacts=new Map(), sockets=new Map();
  const add=(map,id,item)=>{
    if (!map.has(id)) map.set(id,[]);
    map.get(id).push(item);
  };
  for(const g of [...layer.svg.querySelectorAll(edgeSelector),...(layer.ribbon||[])]) {
    const key=keyOf(g);
    const [from,to]=relations?.get(key)||key.split('/');
    const edge={key,from,to,g,shaft:g.querySelector('[data-shaft],.rt-edge-line')};
    if (!edge.shaft || !layer.buttons.has(from) || !layer.buttons.has(to)) throw Error('连线缺少端点 '+key);
    wires.set(key,edge);
    add(adjacent,from,edge);
    add(adjacent,to,edge);
  }
  for(const el of layer.svg.querySelectorAll('[data-plugs]')) {
    add(contacts,el.dataset.socket,el);
    for(const key of el.dataset.plugs.split(' ')) add(sockets,key,el);
  }
  return Object.assign(layer,{wires,adjacent,contacts,sockets});
}

// Shared trunks can overlap exactly. Close rails are only a few pixels apart.
// Rank just the hit candidates by distance in the path's own coordinates,
// without reading pixels or calling getPointAtLength along a very long path.
let pen;
function closest(layer,point,first) {
  const candidates=new Set([first]);
  for (const el of document.elementsFromPoint(point.x,point.y)) {
    const wire=el.closest(edgeSelector);
    if (wire && (layer.svg.contains(wire)||wire.dataset.ribbonWire)) {
      const edge=layer.wires.get(keyOf(wire));
      if (edge) candidates.add(edge);
    }
  }
  if(candidates.size===1) return [first];
  pen ||= document.createElement('canvas').getContext('2d');
  pen.lineCap=pen.lineJoin='round';
  const m=first.shaft.getScreenCTM().inverse();
  const p=new DOMPoint(point.x,point.y).matrixTransform(m);
  const distances=[];
  for (const edge of candidates) {
    const d=edge.shaft.getAttribute('d');
    if(edge.d!==d) { edge.d=d; edge.geometry=new Path2D(d); }
    let lo=0,hi=32*Math.hypot(m.a,m.b);
    for(let i=0;i<8;i++) {
      pen.lineWidth=(lo+hi)/2;
      if(pen.isPointInStroke(edge.geometry,p.x,p.y)) hi=pen.lineWidth;
      else lo=pen.lineWidth;
    }
    distances.push({edge,distance:hi});
  }
  const best=Math.min(...distances.map(o=>o.distance));
  return distances.filter(o=>o.distance<=best+.18*Math.hypot(m.a,m.b)).map(o=>o.edge);
}

function foreground(edge) {
  // Overlay only ink, never reorder hit targets under a stationary cursor.
  const g=document.createElementNS(ns,'g');
  g.setAttribute('class','af-overwire');
  g.setAttribute('pointer-events','none');
  g.setAttribute('aria-hidden','true');
  const path=edge.shaft.getAttribute('d');
  for(const [ink,width] of [['#fffdf6',6.8],[edge.shaft.getAttribute('stroke') || '#255466',3.35]]) {
    const line=document.createElementNS(ns,'path');
    line.setAttribute('d',path);
    line.setAttribute('fill','none');
    line.setAttribute('stroke',ink);
    line.setAttribute('stroke-width',width);
    line.setAttribute('vector-effect','non-scaling-stroke');
    line.setAttribute('stroke-linecap',width<4 && edge.shaft.hasAttribute('stroke-dasharray')?'butt':'round');
    line.setAttribute('stroke-linejoin','round');
    if (width<4) for (const attr of ['marker-end','stroke-dasharray']) {
      const v=edge.shaft.getAttribute(attr);
      if (v) line.setAttribute(attr,v);
    }
    g.append(line);
  }
  if (edge.shaft.dataset.rail) {
    const [x,start,end]=edge.shaft.dataset.rail.split(' ').map(Number);
    g.insertAdjacentHTML('beforeend',spineMarks({x,start,end},edge.g.dataset.signal,edge.shaft.getAttribute('stroke')));
  }
  return g;
}

export function createHighlight(viewport,{signal,active,scope,size,reveal,related,enabled=()=>true}) {
  const overview=!!reveal;
  let current,point,queued,cursor,delay,frame=0,refreshFrame=0;
  const listen=(el,type,fn,options)=>el?.addEventListener(type,fn,{signal,...options});
  const cards=document.createElement('div');
  cards.className='af-previews';
  const tray=document.createElement('div');
  tray.className='af-wire-tray';
  tray.hidden=true;
  tray.innerHTML='<span aria-live="polite"></span><button type="button" data-cycle title="切换重合分支（[ 或 ]）"></button><button type="button" data-dismiss aria-label="取消连线高亮">×</button>';
  const [caption,cycle,dismiss]=tray.children;
  if(!overview) scope.append(tray);
  const marked=new Set();
  function mark(el,name) {
    if(!el) return;
    el.dataset.lit=name;
    marked.add(el);
  }
  function clear() {
    clearTimeout(delay);
    cancelAnimationFrame(frame);
    cancelAnimationFrame(refreshFrame);
    frame=refreshFrame=0;
    queued=null;
    if(!current) return;
    for(const el of marked) delete el.dataset.lit;
    marked.clear();
    delete current.layer.svg.dataset.isolate;
    current.ink?.remove();
    cards.replaceChildren();
    cards.remove();
    tray.hidden=true;
    current=null;
  }
  function leave() {
    clearTimeout(delay);
    if (!current?.pinned) delay=setTimeout(clear,130);
  }
  function box() { return clipBox(viewport,size?.()); }
  function refresh() {
    refreshFrame=0;
    if (!current) return;
    const {layer,edge,pinned}=current;
    if (active()!==layer || !layer.svg.isConnected || edge?.g.dataset.shown==='false') { clear(); return; }
    // Native scroll notifications can arrive after the first zoom frame
    // or while two fingers are still down. Suspend previews, but preserve
    // an explicit branch choice until the gesture actually changes layers.
    if (!enabled()) {
      if(!pinned || overview) { clear(); return; }
      cards.remove();
      tray.hidden=true;
      return;
    }
    if (!edge) return;
    const b=box();
    if (!overview) {
      const key=scope.querySelector('.af-key'), header=scope.querySelector('.af-fields');
      const legend=key.getBoundingClientRect();
      const below=legend.height && legend.bottom<=innerHeight;
      const band=below?legend:header.getBoundingClientRect();
      const origin=scope.getBoundingClientRect();
      Object.assign(tray.style,{left:band.left-origin.left+'px',top:band.top-origin.top+'px',width:band.width+'px',height:band.height+'px'});
      tray.hidden=!below&&!pinned;
    }
    previews(cards,layer,edge,b,point);
    if(cards.childElementCount && !cards.isConnected) document.body.append(cards);
    else if(!cards.childElementCount) cards.remove();
  }
  function schedule() {
    if (current && !refreshFrame) refreshFrame=requestAnimationFrame(refresh);
  }
  function describe(layer,id) {
    const n=layer.view.nodes.get(id);
    if(n.row==='stack') return n.label;
    if(n.row) return layer.buttons.get(id).getAttribute('aria-label').split(' · ').slice(0,-2).join(' · ');
    return (n.ref?'#'+n.tick+' ':'')+(n.label || id);
  }
  function updateTray() {
    if(overview) return;
    const {choices,edge,pinned}=current;
    cycle.hidden=choices.length<2;
    cycle.textContent='分支 '+(choices.indexOf(edge)+1)+' / '+choices.length+'  ›';
    tray.dataset.pinned=String(pinned);
    dismiss.hidden=!pinned;
  }
  function show(layer,{node,edge,choices=[edge],pinned=false,focus=false}) {
    clearTimeout(delay);
    if (current && current.layer===layer && current.node===node && current.edge===edge) {
      // A branch can join or leave the same rail under the pointer. Only
      // the switcher changes. Keep the foreground and both previews alive.
      const lockChanged=current.pinned!==pinned;
      const changed=current.choices.length!==choices.length ||
        choices.some((choice,i)=>choice!==current.choices[i]);
      Object.assign(current,{choices,pinned,focus});
      if(edge && (changed||lockChanged)) updateTray();
      if(lockChanged) refresh();
      return;
    }
    clear();
    current={layer,node,edge,choices,pinned,focus};
    const incident=edge?[edge]:layer.adjacent.get(node)||[];
    const visible=incident.filter(e=>e.g.dataset.shown!=='false' && (!e.g.dataset.ribbonWire ||
      e.g.parentNode.dataset.enabled==='true' && e.g.style.display!=='none'));
    if (visible.length) layer.svg.dataset.isolate=edge?'wire':'node';
    for(const e of visible) {
      mark(e.g, 'wire');
      mark(e.note,'wire');
      mark(layer.buttons.get(e.from),'from');
      mark(layer.buttons.get(e.to),'to');
      for(const port of layer.sockets.get(e.key)||[]) mark(port,port.dataset.contact==='out'?'from':'to');
    }
    if(node) mark(layer.buttons.get(node),'node');
    if(!edge) return;
    if(!overview) {
      current.ink=foreground(edge);
      const parent=edge.g.parentNode;
      const first=layer.buttons.values().next().value;
      parent.insertBefore(current.ink,first);
      const join=edge.shaft.hasAttribute('data-leader')?' · 书签 · ':'  →  ';
      caption.textContent=describe(layer,edge.from)+join+describe(layer,edge.to);
      caption.title=caption.textContent;
      updateTray();
    }
    refresh();
  }
  function resolve(target,pos) {
    const layer=active();
    if(!layer || !layer.svg || !enabled()) return;
    const el=target?.closest(edgeSelector+','+nodeSelector+',[data-plugs],[data-via]');
    if(!el || !viewport.contains(el)) return;
    const node=nodeId(el);
    if(node) return layer.buttons.get(node)===el ? {node,choices:[]} : null;
    const port=el.dataset.plugs;
    if(port) {
      const choices=port.split(' ').map(k=>layer.wires.get(k)).filter(Boolean);
      return choices.length?{edge:choices[0],choices}:null;
    }
    const edge=layer.wires.get(keyOf(el));
    if(!edge || (edge.g!==el && edge.note!==el && !el.dataset.via) || edge.g.dataset.shown==='false') return;
    const choices=pos && edge.g===el ? closest(layer,pos,edge) : [edge];
    return {edge:choices.includes(current?.edge)?current.edge:choices[0],choices};
  }
  function hover() {
    frame=0;
    if (!queued || current?.pinned || !enabled()) return;
    const {target,x,y}=queued;
    point={x,y};
    const query=resolve(target,point);
    if (query) show(active(),query);
    else leave();
  }
  function move(e) {
    if(e.type==='pointermove') track(e);
    if(current?.pinned || e.pointerType==='touch' || e.buttons || !enabled()) return;
    queued={target:e.target,x:e.clientX,y:e.clientY};
    if(!frame) frame=requestAnimationFrame(hover);
  }
  function cycleBy(delta) {
    const layer=active();
    const origin=current?.edge?.from||nodeId(document.activeElement)||current?.node||nodeId(layer.pressed);
    const choices=current?.edge && current.choices.length>1 ? current.choices :
      layer.adjacent.get(origin || current?.edge?.from) || [];
    if(!choices.length) return false;
    const i=choices.indexOf(current?.edge);
    const n=i<0 ? (delta>0?0:choices.length-1) : (i+delta+choices.length)%choices.length;
    show(layer,{edge:choices[n],choices,pinned:true});
    return true;
  }
  function jump(id) {
    const layer=current.layer;
    const node=layer.buttons.get(id);
    if (overview) { clear(); reveal(id); return; }
    clearTimeout(delay);
    current.pinned=true;
    updateTray();
    const r=bodyOf(node).getBoundingClientRect(), b=box();
    viewport.scrollBy({left:(r.left+r.right-b.left-b.right)/2,top:(r.top+r.bottom-b.top-b.bottom)/2,behavior:'instant'});
    viewport.focus({preventScroll:true});
    schedule();
  }
  function toggleWire(target,position) {
    if(overview || !enabled() || !target?.closest('[data-wire]')) return false;
    const hit=resolve(target,position);
    if(!hit?.edge) return false;
    viewport.focus({preventScroll:true});
    point=position;
    if(current?.pinned && current.edge===hit.edge) clear();
    else show(active(),{...hit,pinned:true});
    return true;
  }
  // Mouse clicks and wheels can round a precise PointerEvent down to
  // integer CSS pixels. At a fork that can select another reader. Reuse
  // the subpixel position only for the same pixel of the same gesture.
  function track(e) {
    cursor=e.pointerType==='touch'?null:{x:e.clientX,y:e.clientY};
  }
  function position(e) {
    return cursor && Math.floor(cursor.x)===e.clientX && Math.floor(cursor.y)===e.clientY ?
      cursor : {x:e.clientX,y:e.clientY};
  }
  listen(viewport,'pointermove',move);
  listen(viewport,'pointerover',move);
  listen(viewport,'pointerup',track);
  listen(viewport,'pointercancel',()=>{cursor=null;});
  listen(viewport,'pointerleave',()=>{cursor=null; cancelAnimationFrame(frame); frame=0; leave();});
  // A browser can snap a tap to a nearby focusable node even when the
  // reported fingertip is centred on a rail. Use the original coordinates
  // for a stationary touch, leaving panning and pinching to the canvas.
  let touch,consumed=false;
  listen(viewport,'pointerdown',e=>{
    track(e);
    if(!overview && e.pointerType==='touch') return;
    if(overview || (!current?.pinned && !e.target.closest('[data-wire]'))) clear();
  });
  if(!overview) {
    listen(document,'pointerdown',e=>{
      touch=null;
      consumed=false;
      if(e.pointerType!=='touch' || !e.isPrimary) return;
      const control=tray.contains(e.target)||cards.contains(e.target)?e.target.closest('button'):null;
      if(control || viewport.contains(e.target)) touch={id:e.pointerId,x:e.clientX,y:e.clientY,control};
    },{capture:true});
    listen(document,'pointercancel',()=>{touch=null;});
    listen(document,'pointerup',e=>{
      const tap=touch;
      touch=null;
      if(!tap || tap.id!==e.pointerId || Math.hypot(tap.x-e.clientX,tap.y-e.clientY)>6) return;
      // During a fling there may be a pointerup but no synthetic click.
      if(tap.control) {
        if(!tap.control.isConnected || !current) return;
        consumed=true;
        tap.control.click();
      } else consumed=toggleWire(document.elementFromPoint(tap.x,tap.y),tap);
    });
    listen(document,'click',e=>{
      if(!consumed || !e.detail) return;
      consumed=false;
      e.preventDefault();
      e.stopImmediatePropagation();
      viewport.focus({preventScroll:true});
    },{capture:true});
  }
  listen(viewport,'focusin',e=>{
    if(current?.pinned||!e.target.matches(':focus-visible')) return;
    const query=resolve(e.target);
    if(query) { point=null; show(active(),{...query,focus:true}); }
  });
  listen(viewport,'focusout',()=>{if(current?.focus) leave();});
  // Neighbour controls, tensor transfers and recorded time bars point to
  // the same objects. Reading them must not change the selected operation.
  if (related) {
    const references='[data-goto],[data-local-step],[data-light-wire],[data-time-event]';
    const inspect=e=>{
      if (current?.pinned || !enabled() || e.pointerType==='touch') return;
      const target=e.target.closest(references);
      if(!target) return;
      const layer=active();
      const {key,id}=related(target.dataset);
      const edge=layer.wires.get(key);
      if(!edge && !layer.buttons.has(id)) return;
      point=null;
      show(layer,edge?{edge}:{node:id,choices:[]});
    };
    const release=e=>{if(e.target.closest(references)) leave();};
    listen(scope,'pointerover',inspect);
    listen(scope,'pointerout',release);
    listen(scope,'focusin',inspect);
    listen(scope,'focusout',release);
  }
  listen(viewport,'click',e=>{
    if(toggleWire(e.target,position(e))) e.stopPropagation();
    else if(!overview && current?.pinned) clear();
  });
  listen(scope,'keydown',e=>{
    if(e.key==='Escape' && current?.pinned) {
      e.stopPropagation(); e.preventDefault(); clear(); viewport.focus({preventScroll:true}); return;
    }
    if(overview || e.ctrlKey || e.metaKey || e.altKey || !enabled()) return;
    if(!viewport.contains(e.target) && !tray.contains(e.target) &&
        (!current?.edge || e.target.closest('input,select,textarea,[contenteditable]'))) return;
    if(current?.pinned && (e.key==='Home'||e.key==='End')) {
      e.preventDefault();
      jump(e.key==='Home'?current.edge.from:current.edge.to);
      return;
    }
    if ((e.key==='['||e.key===']') && cycleBy(e.key==='['?-1:1)) e.preventDefault();
  },{capture:true});
  listen(cycle,'click',e=>{e.stopPropagation(); cycleBy(1);});
  listen(dismiss,'click',e=>{e.stopPropagation(); clear();viewport.focus({preventScroll:true});});
  if(!overview) listen(scope,'pointerdown',e=>{
    if(e.target.closest('[data-timing], [data-essay], [data-flow-exit]')) clear();
  });
  for(const el of [cards,tray]) {
    listen(el,'pointerenter',()=>clearTimeout(delay));
    listen(el,'pointerleave',leave);
    listen(el,'focusin',()=>clearTimeout(delay));
    listen(el,'focusout',leave);
  }
  listen(cards,'click',e=>{
    const button=e.target.closest('[data-preview]');
    if(button && current) jump(button.dataset.endpoint);
  });
  listen(cards,'keydown',e=>{
    if(e.key==='Escape'){ clear(); viewport.focus({preventScroll:true}); }
  });
  listen(viewport,'scroll',schedule,{passive:true});
  for(const target of [window,window.visualViewport]) {
    listen(target,'resize',schedule,{passive:true});
    listen(target,'scroll',schedule,{passive:true});
  }
  // Do not bind the abort handler to its own signal. It must still be
  // present after the browser has removed the delegated event listeners.
  signal.addEventListener('abort',()=>{ clear(); tray.remove(); },{once:true});
  function snapshot() {
    if (!current?.pinned || !current.edge) return;
    return {key:current.edge.key,choices:current.choices.map(e=>e.key)};
  }
  function restore(saved) {
    if(!saved) return;
    const layer=active(), edge=layer.wires.get(saved.key);
    if(edge) show(layer,{edge,pinned:true,choices:saved.choices.map(k=>layer.wires.get(k)).filter(Boolean)});
  }
  // A wide hit area can cover several rails. Wheel and pinch must use
  // exactly the read that hover or bracket navigation has resolved.
  return {clear,schedule,snapshot,restore,position,readKey:(el,p)=>resolve(el,p)?.edge?.key};
}
