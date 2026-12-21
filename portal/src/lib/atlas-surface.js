import { drawFigure } from './atlas-figure.js';
import { layerWeights } from './atlas-math.js';
import { mathAt } from './atlas-projection.js';
import { contourSVG } from './atlas-contours.js';
import { continuityWindow } from './atlas-continuity.js';
import { stackField, stackMap } from './atlas-stack-map.js';
import { instructions, siteOf } from './atlas-instructions.js';
import { drawMicro } from './atlas-micro-figure.js';
import { lifeBand } from './atlas-lifespan.js';
import { annotateWire, createHighlight, indexWires } from './atlas-highlight.js';

import { clamp, centre as cy, levels, sequence, ease, mix, depthAt, interpolateDepth, travelTime, pose, paper, correspondence } from './atlas-bloom.js';
import { BLOOM_MS, wheelTravel, WHEEL_GAIN } from './atlas-zoom.js';
import { bodyAt, focusOf, projectReads, readAt } from './atlas-bloom-anchor.js';
import { bloomView } from './atlas-bloom-view.js';
import { hints } from './atlas-bloom-hints.js';

// Resting projections own the interaction. Between them a single viewport
// follows the same calls, ports, read paths and lifecycle markers.
export function createSurface(drawing, { uid, signal, start, change, refine, fold }) {
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  let zoom = start, target = start, frame, wheelFrame, wheelPoint, wheelLock, pinch, settle;
  let recentAnchor, foldMotion, automatic, motion;
  let depth, bloom, detail, emphasis;
  let layers, box, selected, small, extent, bridge, tree, wheelTarget, timing;
  const STACK=levels.indexOf('stack'), SOURCE=levels.indexOf('source');
  const variants=new Map();
  let front = levels.indexOf(layerWeights(start).level);
  let role, fieldItems=[];
  const active = () => layers[front];
  function related(d) {
    const {view,buttons,wires}=active();
    const id=selected[front].id;
    const resolve=op=>view.owner?.get(op)||op;
    if(d.timeEvent!=null) {
      const event=timing?.events[Number(d.timeEvent)];
      return {id:front===SOURCE?event?.ids[0]:resolve(event?.ops[0])};
    }
    if(d.lightWire && front!==SOURCE) return {key:d.lightWire.split('/').map(resolve).join('/')};
    const item=front===SOURCE?d.localStep:resolve(d.goto);
    if (!buttons.has(item)) return {};
    const key=[id+'/'+item,item+'/'+id].find(k=>wires.has(k));
    return {key,id:item};
  }
  const trace = createHighlight(drawing,{signal,active,related,scope:drawing.closest('.rt-flow'),
    enabled:()=>box && !box.hasAttribute('data-moving') && !pinch});
  function aligned(op) {
    const nodes=[op, mathAt(layers[1].view,op), layers[2].view.locate(op,role), layers[STACK].view.locate(op)];
    if (layers[SOURCE]) nodes.push(layers[SOURCE].view.locate(op));
    return nodes;
  }

  function indexLayer(view,svg,prefix) {
    const {width,height}=svg.viewBox.baseVal;
    const items=svg.querySelectorAll('[data-op],[data-math-node],[data-journey],[data-stack-node],[data-instruction]');
    return indexWires({tree,view,svg,width,height,prefix,groups:new Map(),
      buttons:new Map(Array.from(items,el=>[el.dataset.op||el.dataset.mathNode||el.dataset.journey||el.dataset.stackNode||el.dataset.instruction,el])),
      paths:new Map(Array.from(svg.querySelectorAll('[data-read]'),el=>[el.dataset.read,el]))});
  }
  function sourceLayer(n,variant) {
    const site=siteOf(tree,n.id);
    if (!site) return false;
    const old=layers[SOURCE];
    if (old?.view.site.key===site.key && (!variant||variant===old.view.variant)) return true;
    const stack=n.unit?.stack;
    const preference=stack==='vision'?'vision':tree.model==='wan'&&['vae','decode'].includes(stack)?stack:
      ['attend','crossAttend'].includes(site.key)?'attend':site.key;
    const view=instructions(tree,n.id,variant||variants.get(preference));
    if (variant && view.options.length>1) variants.set(preference,view.variant);
    const prefix=uid+'-source';
    old?.svg.remove();
    box.insertAdjacentHTML('beforeend',drawMicro(tree,view,{uid:prefix,small,timing}));
    layers[SOURCE]=indexLayer(view,box.lastElementChild,prefix);
    renderFields(layers[SOURCE],fieldItems,role);
    return true;
  }
  // Only after explicit intent. Give the browser a layout pass for the
  // requested SVG before the first split, keeping one set of controls.
  function previewSource() {
    if (signal.aborted || front!==0 || !selected || zoom!==target || pinch ||
        box.hasAttribute('data-moving') || !sourceLayer(selected[0])) return;
    const layer=layers[SOURCE];
    if (layer.svg.dataset.live!==undefined) return;
    selected[SOURCE]=layer.view.locate(selected[0]);
    layer.svg.style.visibility='hidden';
    layer.svg.dataset.live='false';
    layer.svg.setAttribute('aria-hidden','true');
    layer.svg.setAttribute('inert','');
    for (const node of layer.buttons.values()) node.setAttribute('tabindex','-1');
  }
  function lifetime(layer,n) {
    layer.svg.querySelector('[data-lifespan]')?.remove();
    layer.svg.insertAdjacentHTML('beforeend',lifeBand(tree,layer.view,n,selected[0]));
  }
  function select(layer, n) {
    const { svg, buttons, paths } = layer;
    const el = buttons.get(n.id);
    if (el === layer.pressed) return;
    layer.pressed?.setAttribute('aria-pressed', 'false');
    // Reading uses the same edges as tracing. Keep this distinct from
    // data-lit so a transient hover cannot erase the reader's neighbourhood.
    for (const thing of layer.reading || []) thing.removeAttribute('data-reading-edge');
    layer.reading=[];
    for (const edge of layer.adjacent.get(n.id)||[]) {
      const incoming=edge.to===n.id;
      const peer=buttons.get(incoming?edge.from:edge.to);
      for (const thing of [edge.g,peer]) {
        thing.dataset.readingEdge=incoming?'input':'output';
        layer.reading.push(thing);
      }
    }
    layer.pressed = el;
    el.setAttribute('aria-pressed', 'true');
    if (layer.view.kind==='source'||layer.view===layers[0].view) {
      for(const other of layer.together||[]) other.removeAttribute('data-together');
      const peers=layer.view.kind==='source' && !n.origin ? layer.view.rows[n.rank].map(a=>a.id) :
        n.fused && n.parallel ? n.parallel : [];
      layer.together=peers.filter(id=>id!==n.id).map(id=>buttons.get(id)).filter(Boolean);
      for(const other of layer.together) other.setAttribute('data-together','');
    }
    if (n.row==='stack') {
      for (const path of svg.querySelectorAll('[data-tracing]')) path.removeAttribute('data-tracing');
      for (const edge of layer.adjacent.get(n.id)||[]) edge.shaft.dataset.tracing='';
      return;
    }
    if (n.row) return;
    for (const path of svg.querySelectorAll('[data-tracing]')) {
      path.removeAttribute('data-tracing');
    }
    const first = buttons.values().next().value;
    for (const key of [...n.inputs.map(a => a + '/' + n.id), ...n.outputs.map(b => n.id + '/' + b)]) {
      const path = paths.get(key);
      path.dataset.tracing = '';
      first.before(path.parentElement);
    }
  }
  function mount(nextTree, ops, math, result, narrow, clock) {
    trace.clear();
    timing=clock;
    // The enclosing grid already fixes the scrollport. Read it before adding
    // the SVGs so an unstyled, as-yet unscaled stack is never laid out.
    extent=measure();
    // A changed graph invalidates any anchor held by an unfinished gesture.
    cancelAnimationFrame(frame);
    cancelAnimationFrame(wheelFrame);
    clearTimeout(settle);
    retire();
    clearDetail();
    if (pinch) pinch.lock=null;
    recentAnchor=wheelLock=foldMotion=automatic=motion=null;
    wheelTarget=null;
    fieldItems=[];
    role=null;
    tree=nextTree;
    zoom = target;
    front=levels.indexOf(layerWeights(zoom).level);
    small = narrow;
    const params = { experiment: result, small, timing };
    const continuity = continuityWindow(tree);
    const stack = stackMap(tree,{uid:uid+'-stack'});
    drawing.innerHTML = '<div class="af-paper">' +
      drawFigure(tree, ops, { ...params, uid, mathView: math }) +
      drawFigure(tree, math, { ...params, uid: uid + '-math' }) + continuity.svg + stack.svg + '</div>';
    box = drawing.firstElementChild;
    layers = [ops, math, continuity, stack].map((view,i)=>indexLayer(view,box.children[i],uid+(i?'-'+levels[i]:'')));
  }
  function measure() {
    return { width:drawing.clientWidth,height:drawing.clientHeight,outerWidth:drawing.offsetWidth };
  }
  function anchor(point, preserve = false) {
    const layer=active(), left=drawing.scrollLeft, top=drawing.scrollTop;
    let node=selected[front];
    // layer.tx/ty include the last committed scroll and any fractional
    // residual. A native scroll does not force the SVGs to be repositioned.
    const sx=layer.tx-left,sy=layer.ty-top;
    let x=extent.width/2,y=extent.height*.45;
    if(!point && preserve) {
      const px=node.x*layer.scale+sx,py=cy(node)*layer.scale+sy;
      if(px>=0 && px<=extent.width && py>=0 && py<=extent.height) {
        x=px; y=py;
      } else point={x,y};
    }
    let dx=0,dy=0,read,mini;
    if(point) {
      x=point.x; y=point.y;
      const px=(x-sx)/layer.scale,py=(y-sy)/layer.scale;
      node=bodyAt(layer,px,py,node);
      dx=px-node.x; dy=py-cy(node);
      if(point.key) read=readAt(layer,point.key,px,py);
      if(!read && detail?.outer===layer) mini=detail.hit(node.id,px,py);
    }
    const inside=!read && Math.abs(dx)<=node.width/2 && Math.abs(dy)<=node.height/2;
    const ops=layers[0].view;
    const op=front===0 ? node : ops.nodes.get(ops.owner.get(node.origin||node.focus||node.op));
    const nodes=selected.includes(node)||!op ? [...selected] : aligned(op);
    nodes[front]=node;
    const pinned=point?.pin||trace.snapshot();
    return {nodes,dx,dy,inside,fx:dx/node.width,fy:dy/node.height,x,y,left,top,mini,
      start:front,precise:!!point||preserve,
      pin:pinned&&{...pinned,layer:front},read:read&&{...read,layer:front}};
  }
  function scaleAt(i,layer,z) {
    const {width,height}=extent;
    const ratio=i===SOURCE ? Math.max(.5,1+(z-1.54)*.87) : i===0 ? z : small ? .89+(z-.54)*.5 : z+.14;
    return i===STACK ? Math.min(width/layer.width,Math.max(.73,height/layer.height))*(1+(z-.2)*1.3)
      : i===2 ? Math.min(width/layer.width,Math.max(.66,height/layer.height))*(.98+(z-.38)*1.35)
      : Math.min(890,width)*ratio/layer.width;
  }
  function expose(layer,i,enabled) {
    const {svg}=layer;
    if(svg.dataset.live===String(enabled)) return;
    svg.dataset.live=String(enabled);
    svg.toggleAttribute('inert',!enabled);
    svg.setAttribute('aria-hidden',String(!enabled));
    for(const node of layer.buttons.values()) node.setAttribute('tabindex',enabled?'0':'-1');
    if(i===STACK) svg.querySelector('[data-stack-depth]').setAttribute('tabindex',enabled?'0':'-1');
  }
  function retire() {
    bloom?.svg.remove();
    bloom=null;
  }
  function clearDetail() {
    detail?.remove();
    detail=null;
  }
  function reveal(lock,poses,w) {
    const alphas=layers.map(()=>0);
    const floor=Math.floor(depth),t=depth-floor;
    const i=sequence[floor],j=sequence[floor+1];
    const opening=t<=.41;
    const hint=layers[j] && t>.0001 && t<.9999 && (opening||t>=.72);
    if(detail && (!hint || detail.outer!==layers[i] || detail.inner!==layers[j] || detail.opening!==opening)) clearDetail();
    // A rapid traversal already carries the child outlines in the
    // moving SVG. Build an interactive preview only if it will be used
    // at rest. Keep an existing preview until the handoff is complete.
    const stop=hint && depthAt(target)-floor;
    if(hint && (detail || (opening?stop>0 && stop<=.22001:stop>=.81999 && stop<1))) {
      detail??=hints(layers[i],layers[j],correspondence(tree,layers[i].view,layers[j].view),opening);
      detail.show(t);
    }
    if(t<=.22001 || t>=.81999 || !layers[j]) {
      retire();
      alphas[front]=1;
    } else {
      if(bloom?.outer!==layers[i] || bloom?.inner!==layers[j] || bloom.lock!==lock) {
        retire();
        bloom=bloomView(box,layers[i],layers[j],extent,lock,focusOf(lock,i,j));
      }
      const pair=bloom.paint(poses[i],poses[j],(t-.22)/.6);
      alphas[i]=pair.coarse;
      alphas[j]=pair.fine;
    }
    if(box.dataset.hasFields==='false') box.style.setProperty('--contour',w.contours.toFixed(3));
    emphasis=(.32+.68*w.contours).toFixed(3);
    for(const [i,layer] of layers.entries()) {
      const {svg,scale,tx,ty}=layer;
      const enabled=front===i;
      expose(layer,i,enabled);
      if(alphas[i]>0) svg.style.transform=`translate(${tx}px, ${ty}px) scale(${scale})`;
      svg.style.opacity=alphas[i].toFixed(3);
      // The transient SVG owns the whole crossover. Hide a resting
      // projection once at its root, without restyling each port or label.
      svg.style.visibility=alphas[i]>0?'visible':'hidden';
      if(enabled && alphas[i]>0) for(const g of layer.groups.values()) {
        if(g.style.display!=='none') g.style.opacity=g.dataset.emphasis==='true'?1:emphasis;
      }
    }
  }
  function paint(z,lock,preview=false,prepare,phase) {
    zoom=z;
    motion=preview?lock:null;
    const w=layerWeights(z);
    const previous=front;
    const restoreFocus=active().svg.contains(document.activeElement);
    depth=phase??depthAt(z);
    front=sequence[Math.round(depth)];
    if(previous!==front) trace.clear();
    const poses=layers.map((layer,i)=>pose(lock,i,layer,extent,scaleAt(i,layer,z)));
    const pan=lock?.pan;
    if(pan) for(const p of poses) {
      p.x+=pan.dx*pan.left;
      p.y+=pan.dy*pan.left;
    }
    const stage=active();
    const rect=preview?lock:paper(poses[front],stage,extent);
    if(!preview) {
      box.style.width=rect.width+'px';
      box.style.height=rect.height+'px';
    }
    box.toggleAttribute('data-moving',preview);
    for(const [i,layer] of layers.entries()) {
      layer.tx=poses[i].x+rect.left;
      layer.ty=poses[i].y+rect.top;
      layer.scale=poses[i].s;
    }
    reveal(lock,poses,w);
    if(!preview) {
      wheelLock=null;
      change(zoom,levels[front]);
      prepare?.();
      drawing.scrollLeft=rect.left;
      drawing.scrollTop=rect.top;
      if(lock?.gesture) recentAnchor={lock,left:rect.left,top:rect.top};
      const key=lock?.pinKeys?.[front];
      if(key && trace.snapshot()?.key!==key) {
        const choices=front===lock.pin.layer?lock.pin.choices:lock.pinChoices?.[front]||[key];
        trace.restore({key,choices});
      }
      trace.schedule();
    }
    if(!preview && (previous!==front && restoreFocus ||
        lock?.restoreFocus && document.activeElement===document.body)) {
      stage.pressed?.focus({preventScroll:true});
    }
    if(lock && !preview) lock.restoreFocus=false;
    if(!preview && z>=1.16 && z<=1.23 && !layers[SOURCE]) previewSource();
    // Only undo a group that this same zoom opened. Explicit expansion,
    // moving to a different call, or changing the selected value wins.
    if(!preview && lock?.closing && front===0 && automatic) {
      const {id,threshold}=automatic;
      const route={lock,point:lock.closing,value:target,threshold,open:false};
      target=zoom;
      automatic=null;
      delete lock.closing;
      reflow(id,()=>fold(id),false,null,route);
    }
  }
  function mark(n, focus, align, line, variant, prepare) {
    trace.clear();
    recentAnchor=wheelLock=foldMotion=automatic=null;
    clearBridge();
    cancelAnimationFrame(frame);
    clearTimeout(settle);
    zoom = target;
    if (zoom>1.23 && !sourceLayer(n,variant)) {
      zoom=target=1;
      front=0;
    }
    selected = aligned(n);
    if (layers[SOURCE]) {
      const view=layers[SOURCE].view;
      if (line==='first') selected[SOURCE]=view.nodes.get('i0');
      else if (line==='last') selected[SOURCE]=view.rows.at(-1).at(-1);
      else if (view.nodes.has(line)) selected[SOURCE]=view.nodes.get(line);
    }
    layers.forEach((layer, i) => select(layer, selected[i]));
    for (const layer of layers.slice(0,SOURCE)) lifetime(layer,n);
    if (layers[SOURCE]) lifetime(layers[SOURCE],selected[SOURCE]);
    const lock=align?{nodes:selected,dx:0,dy:0,x:extent.width/2,y:extent.height*.45}:
      active().scale?anchor(null,true):null;
    paint(zoom,lock,false,prepare);
    if (focus) active().pressed.focus({ preventScroll: true });
  }
  function retained() {
    const r=recentAnchor;
    if(r && trace.snapshot()?.key===r.lock.pinKeys?.[front] &&
       Math.abs(drawing.scrollLeft-r.left)<1 && Math.abs(drawing.scrollTop-r.top)<1) return r;
  }
  function captureView() {
    const lock=foldMotion?.lock||motion||retained()?.lock||anchor(null,true);
    return {level:front,lock,automatic,trace:trace.snapshot()};
  }
  function rebase(lock,size) {
    if(lock.clientX==null) return;
    const p=local(lock.clientX,lock.clientY);
    lock.x=clamp(p.x,0,size.width);
    lock.y=clamp(p.y,0,size.height);
  }
  function resize(saved) {
    const size=measure();
    if(!saved && size.width===extent.width && size.height===extent.height) return;
    // Scrollbars and wrapped controls can change the client box between
    // two wheel packets. Do not finish a half-open branch at its target
    // zoom or replace the pointer by the centre of the selection.
    if(!saved && (foldMotion||motion)) {
      const lock=foldMotion?.lock||motion;
      rebase(lock,size);
      Object.assign(extent,size);
      lock.left=drawing.scrollLeft;
      lock.top=drawing.scrollTop;
      if(foldMotion) {
        bloom.lock.left=lock.left;
        bloom.lock.top=lock.top;
      }
      bloom?.sizeViewport();
      if(foldMotion) foldMotion.draw();
      else paint(zoom,lock,true,null,depth);
      return;
    }
    saved??=captureView();
    cancelAnimationFrame(frame);
    clearTimeout(settle);
    recentAnchor=wheelLock=foldMotion=null;
    extent = size;
    // A resize may cross the compact layout boundary and replace all SVGs.
    // Rebind by id and preserve the local point, including a long empty rail.
    const n=active().view.nodes.get(saved.lock.nodes[front]?.id);
    const lock=n && (saved.level===front || saved.lock.gesture) ? saved.lock : anchor();
    if(lock===saved.lock) {
      rebase(lock,size);
      lock.nodes=layers.map((layer,i)=>layer.view.nodes.get(lock.nodes[i]?.id)||selected[i]);
      if(lock.pin && !layers[lock.pin.layer]) lock.pin=null;
      if(lock.read && !layers[lock.read.layer]) lock.read=null;
      lock.wireKeys=lock.pinKeys=null;
      lock.points=null;
      lock.registered=null;
      if(pinch && lock.gesture) pinch.lock=lock;
      if(saved.automatic?.op===selected[0].id) automatic=saved.automatic;
      projectReads(lock,layers);
    }
    paint(target, lock);
    if (saved.level===front) trace.restore(saved.trace);
  }
  function fields(items, pinned) {
    fieldItems=items;
    box.dataset.hasFields = String(items.length > 0);
    if (!items.length) box.style.setProperty('--contour', layerWeights(zoom).contours.toFixed(3));
    const bands = new Set(items.map(c => c.axis === 'role' ? c.key : c.axis));
    const second = items.find(c=>c.secondary);
    if (!second) clearBridge();
    role = pinned;
    const wide = layers[2];
    for (const el of wide.svg.querySelectorAll('[data-band]')) {
      el.style.display = bands.has(el.dataset.band) ? '' : 'none';
      el.dataset.emphasis = String(el.dataset.scopeKey === pinned);
      const comparing = second?.key === el.dataset.scopeKey;
      el.style.stroke = comparing ? second.color : '';
      el.style.strokeDasharray = comparing ? second.dash : '';
      el.style.fill = comparing ? second.color : '';
      el.style.strokeWidth = comparing ? 2.4 : '';
    }
    selected[2] = wide.view.locate(selected[0],role);
    select(wide,selected[2]);
    for (const layer of layers) if (layer!==wide) renderFields(layer,items,pinned);
  }
  function renderFields(layer,items,pinned) {
      const second=items.find(c=>c.secondary);
      const host = layer.svg.querySelector('[data-fields]');
      const cacheKey = c => c.key+(c.secondary?'-second':'');
      const enabled = new Set(items.map(cacheKey));
      for (const c of items) {
        if (layer.groups.has(cacheKey(c))) continue;
        const group = document.createElementNS('http://www.w3.org/2000/svg','g');
        group.dataset.region = c.key;
        group.innerHTML = layer.view.kind==='stack'?stackField(layer.view,c):contourSVG(layer.view, c);
        host.append(group);
        layer.groups.set(cacheKey(c),group);
      }
      for (const [key,g] of layer.groups) {
        const focused = key === pinned || (second && key === cacheKey(second));
        g.dataset.emphasis = String(!!focused);
        g.style.opacity = focused ? 1 : emphasis;
        g.style.display = enabled.has(key) ? '' : 'none';
      }
  }
  function clearBridge() {
    if (!bridge) return;
    bridge.from.removeAttribute('data-sender');
    bridge.path.removeAttribute('data-transfer');
    bridge = null;
  }
  function showTransfer(from,to,sourceOnly=false) {
    const layer = layers[0];
    const a = layer.view.nodes.get(from), b = layer.view.nodes.get(to);
    if (!a || !b) return;
    const full = b.y+b.height-a.y+28;
    const base = Math.min(890,extent.width)/layer.width;
    const ratio = clamp(extent.height/(full*base),.8,1);
    // Respect the text size floor. A remote producer can still be reached
    // from the transfer control without losing the selected receiver.
    setZoom(ratio,null,false);
    const fits = full*layer.scale<=extent.height+.1;
    const centre = fits ? (a.y+b.y+b.height)/2 : cy(sourceOnly?a:b);
    drawing.scrollTop = centre*layer.scale+layer.ty-extent.height/2;
    clearBridge();
    const path = layer.paths.get(from+'/'+to);
    bridge = { path,from:layer.buttons.get(from) };
    bridge.from.dataset.sender = '';
    path.dataset.transfer = '';
    layer.buttons.values().next().value.before(path.parentElement);
    return fits;
  }
  const viewport=layer=>({x:layer.tx-drawing.scrollLeft,y:layer.ty-drawing.scrollTop,s:layer.scale});
  function clickPoint(event) {
    return event?.detail && drawing.contains(event.target)?local(event.clientX,event.clientY):null;
  }
  function openAt(value,event,selectNode) {
    const point=clickPoint(event);
    const lock=point && anchor(point);
    selectNode();
    if(lock) {
      rebind(lock);
      lock.resolved=true;
    }
    setZoom(value,point,true,true,lock);
  }
  function openBranch(event) {
    const point=clickPoint(event);
    if(!point) return false;
    const lock=anchor(point);
    if(!lock.mini) return false;
    const stops=[.2,.38,.62,1,1.54];
    setZoom(stops[sequence.indexOf(front)+1],point,true,true,lock);
    return true;
  }
  // Manual opening and folding use exactly the same correspondence as a
  // change in semantic depth. Unchanged rows translate, without respawning.
  function reflow(id,replace,opening,event,route) {
    if(front!==0) { replace(); return; }
    const aim=route?.lock;
    const old=active(),before=viewport(old);
    const source=opening?old.view.nodes.get(id):selected[0];
    if(!source) { replace(); return; }
    const point=clickPoint(event),px=before.x+source.x*before.s,py=before.y+cy(source)*before.s;
    const x=aim?.x??point?.x??px, y=aim?.y??point?.y??py;
    const fx=aim?.fx??clamp((x-px)/(source.width*before.s),-.5,.5);
    const fy=aim?.fy??clamp((y-py)/(source.height*before.s),-.5,.5);
    if(aim) {
      // A pinch can move its midpoint on the very first sample. Carry
      // the original material point with it before opening any child.
      before.x=x-(source.x+fx*source.width)*before.s;
      before.y=y-(cy(source)+fy*source.height)*before.s;
    }
    replace();
    const next=active(),dest=opening?selected[0]:next.view.nodes.get(id);
    if(!dest || front!==0 || (!aim && (x<0 || y<0 || x>extent.width || y>extent.height))) return;
    const lock={nodes:[...selected],x,y,fx,fy,inside:true,precise:true,dx:0,dy:0};
    lock.nodes[0]=dest;
    paint(zoom,lock);
    if(aim) {
      rebind(aim);
      if(pinch) pinch.lock=aim;
      target=route.value;
    }
    // The resting SVG was built for the initial direction. Keep using
    // the very same parent, children and read paths on every reversal.
    // Only the final endpoint may require a different interactive tree.
    function finish() {
      if(!route) return;
      foldMotion=null;
      if(route.open!==opening) {
        target=zoom;
        if(route.open) refine(parent);
        else fold(id);
        rebind(aim);
      }
      aim.opened=route.open;
      automatic=route.open && selected[0].parents.includes(id) ?
        {id,threshold:route.threshold,op:selected[0].id}:null;
      setZoom(route.value,{...route.point,x:aim.x,y:aim.y},false,false,aim);
    }
    const parent=opening?source:dest,child=opening?dest:source;
    if(reduced.matches) { finish(); return; }
    const after=viewport(next);
    lock.left=drawing.scrollLeft;
    lock.top=drawing.scrollTop;
    const outer=opening?old:next,inner=opening?next:old;
    bloom=bloomView(box,outer,inner,extent,lock,{parent,child,fx,fy,opening});
    let previous=performance.now(),t=opening?0:1;
    const duration=pinch ? 310 : BLOOM_MS;
    const a=opening?before:after,b=opening?after:before;
    if(route) {
      route.draw=draw;
      foldMotion=route;
    }
    box.setAttribute('data-moving','');
    function draw() {
      const dx=aim?aim.x-x:0,dy=aim?aim.y-y:0;
      const shifted=p=>({x:p.x+dx,y:p.y+dy,s:p.s});
      const pair=dx || dy ? bloom.paint(shifted(a),shifted(b),t) : bloom.paint(a,b,t);
      if(aim) next.svg.style.transform=`translate(${after.x+lock.left+dx}px, ${after.y+lock.top+dy}px) scale(${after.s})`;
      next.svg.style.opacity=opening?pair.fine:pair.coarse;
    }
    function tick(now) {
      const forward=route?.open??opening;
      const dt=reduced.matches ? 1 : Math.max(0,now-previous)/duration;
      previous=now;
      t=clamp(t+(forward?dt:-dt),0,1);
      if(t===(forward?1:0)) {
        retire();
        next.svg.style.opacity=1;
        box.removeAttribute('data-moving');
        trace.schedule();
        finish();
        return;
      }
      draw();
      frame=requestAnimationFrame(tick);
    }
    tick(previous);
  }
  function rebind(lock) {
    if(!layers[lock.start]) lock.start=front;
    const index=lock.start,id=lock.nodes[index].id;
    lock.nodes=[...selected];
    lock.nodes[index]=layers[index].view.nodes.get(id)||selected[index];
    lock.left=drawing.scrollLeft;
    lock.top=drawing.scrollTop;
    lock.registered=null;
    lock.rebound=true;
  }
  function prepareZoom(next,lock) {
    const index=lock.start,hit=lock.nodes[index];
    const aim=lock.mini?.n;
    const entering=layerWeights(next).level!==levels[index];
    // Resolve a bookmarked call exactly once. A re-projection can change
    // every SVG identity, but never the body's fractional anchor.
    if(lock.gesture && lock.inside && next>zoom && !lock.resolved &&
        (index===STACK||index===2||index===1) && (aim||hit!==selected[index]) && entering) {
      const child=aim||hit;
      const position=tree.clock.at(child.index??tree.records.get(child.focus||child.members?.[0]||child.op).first);
      lock.resolved=true;
      refine(null,position);
      rebind(lock);
    }
    if(next>1.23 && front!==SOURCE) {
      const candidate=lock.nodes[0];
      if(next>=1.31 && (candidate.jump||candidate.group||candidate!==selected[0])) {
        refine(candidate);
        rebind(lock);
      }
      const n=selected[0],previous=layers[SOURCE];
      if(sourceLayer(n)) {
        if(!selected[SOURCE] || previous!==layers[SOURCE]) {
          selected[SOURCE]=layers[SOURCE].view.locate(n);
        }
        if(index===0 && entering && aim && lock.mini.site===layers[SOURCE].view.site.key) {
          selected[SOURCE]=layers[SOURCE].view.nodes.get(aim.id)||selected[SOURCE];
          lock.nodes[SOURCE]=selected[SOURCE];
        }
        if(layers[SOURCE].pressed!==layers[SOURCE].buttons.get(selected[SOURCE].id)) {
          select(layers[SOURCE],selected[SOURCE]);
          lifetime(layers[SOURCE],selected[SOURCE]);
        }
        if(lock.nodes[SOURCE]!==layers[SOURCE].view.nodes.get(lock.nodes[SOURCE]?.id)) lock.nodes[SOURCE]=selected[SOURCE];
      }
    }
    if(layers[SOURCE] && !lock.nodes[SOURCE]) lock.nodes[SOURCE]=layers[SOURCE].view.locate(lock.nodes[0]);
    if(!layers[SOURCE] && next>=1.36) next=1;
    if(lock.registered!==layers.length) {
      projectReads(lock,layers);
      lock.registered=layers.length;
    }
    return next;
  }
  function moveTo(lock,to,end,ms) {
    cancelAnimationFrame(frame);
    motion=lock;
    box.setAttribute('data-moving','');
    const from=zoom,initial=depth;
    const started=performance.now();
    const tick=now=>{
      const t=reduced.matches ? 1 : clamp((now-started)/ms,0,1);
      const u=lock.tracking?1-(1-t)**2:ease(0,1,t);
      if(lock.pan) lock.pan.left=1-u;
      if(t===1) paint(to,lock,false,null,end);
      else {
        const phase=interpolateDepth(initial,end,lock.tracking?u:t);
        paint(mix(from,to,u),lock,true,null,phase);
        frame=requestAnimationFrame(tick);
      }
    };
    frame=requestAnimationFrame(tick);
  }
  function steerFold(value,point) {
    if(!foldMotion || !point) return false;
    const {lock,threshold}=foldMotion;
    if(!pinch && Math.hypot(point.x-lock.x,point.y-lock.y)>=4) return false;
    foldMotion.point=point;
    foldMotion.open=value>threshold+1e-6;
    target=foldMotion.value=value;
    lock.x=point.x;
    lock.y=point.y;
    lock.clientX=point.clientX;
    lock.clientY=point.clientY;
    if(pinch) pinch.lock=lock;
    return true;
  }
  function setZoom(value,point,animate=true,useSelection=false,provided) {
    value=clamp(value,.2,2);
    if(steerFold(value,point)) return;
    foldMotion=null;
    cancelAnimationFrame(frame);
    clearTimeout(settle);
    const near=l=>l && Math.hypot(point.x-l.x,point.y-l.y)<4;
    let lock=provided || point && (pinch?.lock || (near(wheelLock)&&wheelLock));
    // Reading a source line can take minutes. Keep the return address
    // until the cursor, scroll position, graph or chosen read changes.
    const recent=retained(),at=pinch?.centre||point;
    if(at && !lock && recent && Math.hypot(at.x-recent.lock.x,at.y-recent.lock.y)<.75 &&
        (!at.key || at.key===recent.lock.wireKeys?.[front])) {
      lock=recent.lock;
      lock.left=recent.left;
      lock.top=recent.top;
    }
    if(!lock) lock=anchor(at,!useSelection);
    lock.restoreFocus ||= active().svg.contains(document.activeElement);
    recentAnchor=wheelLock=null;
    if(point) {
      lock.gesture=true;
      lock.x=point.x;
      lock.y=point.y;
      lock.clientX=point.clientX;
      lock.clientY=point.clientY;
    }
    // A folded operation is itself one more level. Unfold its real call
    // before entering the source, even if one wheel event spans both.
    const candidate=lock.nodes[0];
    const threshold=Math.max(zoom,point?.wheel ? 1.22 : 1.08);
    if(point && lock.inside && front===0 && lock.start===0 && candidate.group &&
        !candidate.run && value>threshold+1e-6 && !lock.opened) {
      target=zoom;
      reflow(candidate.id,()=>refine(candidate),true,null,{lock,point,value,threshold,open:true});
      return;
    }
    const initial=zoom,startDepth=depth;
    const old=!point && useSelection ? viewport(active()):null;
    target=prepareZoom(value,lock);
    lock.closing=lock.inside && automatic && lock.nodes[0].id===automatic.op &&
      target<=automatic.threshold+1e-6 ? point : null;
    // Even a single tick from source to the overview must pass back
    // through the folded parent. Keep the true target for wheel deltas.
    const next=lock.closing && layerWeights(target).abstract ? clamp(zoom,.8,1) : target;
    if(point && pinch) pinch.lock=lock;
    const end=depthAt(next);
    if(reduced.matches || (!point&&!animate) || (zoom===next && depth===end)) {
      paint(next,lock);
      return;
    }
    if(old) {
      const begin=pose(lock,front,active(),extent,scaleAt(front,active(),initial));
      lock.pan={dx:old.x-begin.x,dy:old.y-begin.y,left:1};
    }
    if(lock.rebound) {
      lock.rebound=false;
      paint(initial,lock,true,null,Math.min(startDepth,layers.length-1));
    }
    const distance=Math.abs(depth-end);
    if(point && !animate) {
      if(!pinch) wheelLock=lock;
      // A trackpad can send new targets before the previous frame. Do
      // not restart a slow ease-in on every packet or round on release.
      lock.tracking=box.hasAttribute('data-moving');
      if(distance<.09) {
        paint(next,lock,true,null,end);
        settle=setTimeout(()=>paint(next,lock),90);
      } else moveTo(lock,next,end,pinch ? Math.min(520,150+distance*189) : travelTime(depth,end));
    } else moveTo(lock,next,end,travelTime(depth,end));
  }
  function local(x, y) {
    const r = drawing.getBoundingClientRect();
    return { x:x-r.left-drawing.clientLeft,y:y-r.top-drawing.clientTop,clientX:x,clientY:y };
  }
  drawing.addEventListener('wheel', event => {
    if (!event.ctrlKey && !event.metaKey && (drawing.dataset.wheelZoom!=='true' || event.shiftKey)) return;
    if (!event.deltaY) return;
    event.preventDefault();
    const dy = wheelTravel(event);
    wheelTarget = clamp((wheelTarget??target) * Math.exp(-dy * WHEEL_GAIN), .20, 2);
    const cursor=trace.position(event);
    wheelPoint = local(cursor.x,cursor.y);
    wheelPoint.wheel=true;
    // Save the pin before queued scroll/hover work can clear its DOM ink.
    wheelPoint.pin=trace.snapshot();
    if(event.target.closest('[data-wire]')) wheelPoint.key=trace.readKey(event.target,cursor);
    cancelAnimationFrame(wheelFrame);
    if(steerFold(wheelTarget,wheelPoint)) {
      wheelTarget=null;
      return;
    }
    wheelFrame = requestAnimationFrame(() => {
      const z=wheelTarget;
      wheelTarget=null;
      setZoom(z,wheelPoint,false);
    });
  }, { signal, passive: false });
  let pan,blockClick=false;
  drawing.addEventListener('pointerdown',e=>{
    blockClick=false;
    if (e.pointerType!=='mouse' || e.button!==0 || e.target===drawing || e.target.closest('[data-stack-depth]')) return;
    pan={id:e.pointerId,x:e.clientX,y:e.clientY,left:drawing.scrollLeft,top:drawing.scrollTop};
  },{signal});
  drawing.addEventListener('pointermove',e=>{
    if (!pan || e.pointerId!==pan.id) return;
    if (!(e.buttons&1)) { pan=null; return; }
    const dx=pan.x-e.clientX,dy=pan.y-e.clientY;
    if (!blockClick) {
      if (Math.hypot(dx,dy)<5) return;
      drawing.setPointerCapture(pan.id);
      drawing.dataset.panning='';
      blockClick=true;
    }
    drawing.scrollTo(pan.left+dx,pan.top+dy);
  },{signal});
  for (const key of ['pointerup','pointercancel','lostpointercapture']) drawing.addEventListener(key,e=>{
    if (pan?.id===e.pointerId) { pan=null; delete drawing.dataset.panning; }
  },{signal});
  drawing.addEventListener('click',e=>{
    if (blockClick && e.detail) { blockClick=false; e.stopImmediatePropagation(); e.preventDefault(); }
  },{signal,capture:true});
  const distance = (a, b) => Math.max(1, Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY));
  function endPinch() {
    if(!pinch) return;
    pinch.events.abort();
    pinch=null;
    if(!signal.aborted) trace.schedule();
  }
  function movePinch(event) {
    if (!pinch || event.target!==event.currentTarget || event.touches.length!==2) return;
    if (event.cancelable) event.preventDefault();
    const [a, b] = event.touches;
    const span=distance(a,b);
    const point=local((a.clientX+b.clientX)/2,(a.clientY+b.clientY)/2);
    if(pinch.last===span && point.x===pinch.lock?.x && point.y===pinch.lock?.y) return;
    pinch.last=span;
    setZoom(pinch.zoom * span / pinch.start,point,false);
  }
  drawing.addEventListener('touchstart', event => {
    endPinch();
    if (event.touches.length !== 2) return;
    const [a,b]=event.touches;
    if (!drawing.contains(a.target) || !drawing.contains(b.target)) return;
    const events=new AbortController();
    const x=(a.clientX+b.clientX)/2,y=(a.clientY+b.clientY)/2;
    const centre=local(x,y),el=document.elementFromPoint(x,y);
    centre.pin=trace.snapshot();
    if(el?.closest('[data-wire]')) centre.key=trace.readKey(el,{x,y});
    pinch = { events, start:distance(a,b), zoom, centre };
    // Browsers deliver the entire touch sequence to the original targets.
    // A bookmark can replace both SVGs mid-pinch. In that case touchmove
    // and touchend no longer bubble to the drawing or the document.
    for (const el of new Set([a.target,b.target])) {
      el.addEventListener('touchmove',movePinch,{signal:events.signal,passive:false});
      el.addEventListener('touchend',endPinch,{signal:events.signal});
      el.addEventListener('touchcancel',endPinch,{signal:events.signal});
    }
  }, { signal, passive:true });
  signal.addEventListener('abort', () => { endPinch(); retire(); clearDetail(); cancelAnimationFrame(frame); cancelAnimationFrame(wheelFrame); clearTimeout(settle); });
  return { mount, mark, resize, captureView, setZoom, reflow, openAt, openBranch, fields, previewSource, showTransfer, journey: id => layers[2].view.nodes.get(id),
    annotate:svg=>annotateWire(svg,trace.snapshot()),
    get moving() { return !!(motion||foldMotion); },
    get source() { return layers[SOURCE]?.view; },get instruction() { return selected[SOURCE]; },
    get sheet() {return active().view;},get cursor() {return selected[front];},
    get abstract() { return front===1 || front===2 || front===STACK; }, get level() { return levels[front]; }, get zoom() { return target; } };
}
