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

const clamp = (value, lo, hi) => Math.max(lo, Math.min(hi, value));
const cy = n => n.y + n.height / 2;

// There is one scroll coordinate system. Only the active SVG sets its extent.
// At crossover, translate the other SVG so the same read stays under the
// pointer. No text measurement, SVG rebuild or graph layout in an animation.
export function createSurface(drawing, { uid, signal, start, change, refine }) {
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  let zoom = start, target = start, frame, wheelFrame, wheelPoint, wheelLock, pinch, settle;
  let recentAnchor;
  let dxView = 0, dyView = 0, emphasis;
  let layers, box, selected, small, extent, bridge, tree, wheelTarget, timing;
  const levels = ['ops','math','continuity','stack','source'];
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
  // requested SVG before the crossfade, without moving either scroll edge
  // or making a second set of controls accessible.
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
    layer.svg.style.setProperty('--label',0);
    for (const node of layer.buttons.values()) node.setAttribute('tabindex','-1');
  }
  function lifetime(layer,n) {
    layer.svg.querySelector('[data-lifespan]')?.remove();
    layer.svg.insertAdjacentHTML('beforeend',lifeBand(tree,layer.view,n));
  }
  function select(layer, n) {
    const { svg, buttons, paths } = layer;
    const el = buttons.get(n.id);
    if (el === layer.pressed) return;
    layer.pressed?.setAttribute('aria-pressed', 'false');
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
    dxView = dyView = 0;
    if (pinch) pinch.lock=null;
    recentAnchor=wheelLock=null;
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
    return { width: drawing.clientWidth, height: drawing.clientHeight };
  }
  function anchor(point, preserve = false) {
    const layer = active();
    let node = selected[front];
    const left = drawing.scrollLeft, top = drawing.scrollTop;
    let x = extent.width / 2, y = extent.height * .45;
    if (!point && preserve) {
      // A toolbar zoom must not pull the reader back to a selection far
      // outside the viewport after a manual scroll.
      const sx = node.x*layer.scale + layer.left + dxView - left;
      const sy = cy(node)*layer.scale + dyView - top;
      if (sx >= 0 && sx <= extent.width && sy >= 0 && sy <= extent.height) {
        x = sx;
        y = sy;
      } else point = { x, y };
    }
    if (point) {
      x = point.x;
      y = point.y;
      const px = (left + x - layer.left - dxView) / layer.scale;
      const py = (top + y - dyView) / layer.scale;
      const distance = n => Math.hypot(n.x - px, (cy(n) - py) * 1.7);
      for (const n of layer.view.nodes.values()) if (distance(n) < distance(node)) node = n;
    }
    const ops = layers[0].view;
    const nodes = selected.includes(node) ? [...selected] : aligned(front === 0 ? node :
      ops.nodes.get(ops.owner.get(node.focus || node.op)));
    nodes[front] = node;
    // Keep the offset from the user's focal point, including clicks between rows.
    const dx = point ? (left + x - layer.left - dxView) / layer.scale - node.x : 0;
    const dy = point ? (top + y - dyView) / layer.scale - cy(node) : 0;
    return { nodes, dx, dy, x, y, left, top };
  }
  function paint(z, lock, preview = false, prepare) {
    zoom = z;
    const w = layerWeights(z);
    const { width } = extent;
    const previous = front;
    const restoreFocus = layers[previous].svg.contains(document.activeElement);
    front = levels.indexOf(w.level);
    if (previous!==front) trace.clear();
    for (const [i, layer] of layers.entries()) {
      const ratio = i===SOURCE ? Math.max(.5,1+(z-1.54)*.87) : i === 0 ? z : small ? .89 + (z - .54) * .5 : z + .14;
      layer.scale = i===STACK ? Math.min(width/layer.width, Math.max(.73,extent.height/layer.height)) * (1+(z-.2)*1.3)
        : i === 2 ? Math.min(width / layer.width, Math.max(.66, extent.height / layer.height)) * (.98 + (z-.38)*1.35)
        : Math.min(890, width) * ratio / layer.width;
      layer.left = Math.max(0, (width - layer.width * layer.scale) / 2);
    }
    const stage = active();
    const px = (i, n) => n.x * layers[i].scale + layers[i].left;
    const py = (i, n) => cy(n) * layers[i].scale;
    const pair = lock?.nodes || selected;
    const cx = px(front, pair[front]);
    const y = py(front, pair[front]);
    const wPaper = Math.max(width, stage.width * stage.scale);
    const hPaper = Math.max(extent.height, Math.ceil(stage.height * stage.scale));
    // The scroll box and range stay still during a gesture. Translate each
    // drawing by the pending scroll instead. Commit the extent only once.
    const leftScroll = lock && clamp(cx + lock.dx * stage.scale - lock.x, 0, wPaper-width);
    const topScroll = lock && clamp(y + lock.dy * stage.scale - lock.y, 0, hPaper-extent.height);
    dxView = preview ? lock.left-leftScroll : 0;
    dyView = preview ? lock.top-topScroll : 0;
    if (!preview) {
      box.style.width = wPaper + 'px';
      box.style.height = hPaper + 'px';
    }
    box.toggleAttribute('data-moving',preview);
    if (box.dataset.hasFields === 'false') box.style.setProperty('--contour', w.contours.toFixed(3));
    emphasis = (.32 + .68 * w.contours).toFixed(3);
    for (const [i, layer] of layers.entries()) {
      const { svg, left, scale } = layer;
      const mix = w[levels[i]];
      const enabled = front === i;
      const alpha = enabled ? .56 + .44 * mix : .66 * mix * mix;
      const tx = dxView + left + cx - px(i, pair[i]);
      const ty = dyView + y - py(i, pair[i]);
      svg.style.transform = `translate(${tx}px, ${ty}px) scale(${scale})`;
      svg.style.opacity = alpha.toFixed(3);
      if (svg.dataset.live !== String(enabled)) {
        svg.dataset.live = String(enabled);
        svg.toggleAttribute('inert', !enabled);
        svg.setAttribute('aria-hidden', String(!enabled));
        // SVGElement does not implement HTMLElement.inert in every browser.
        for (const node of layer.buttons.values()) node.setAttribute('tabindex', enabled ? '0' : '-1');
        if (i===STACK) svg.querySelector('[data-stack-depth]').setAttribute('tabindex',enabled?'0':'-1');
        svg.style.setProperty('--label', enabled ? 1 : 0);
      }
      svg.style.visibility = mix > 0 ? 'visible' : 'hidden';
      if (enabled) for (const g of layer.groups.values()) {
        if (g.style.display !== 'none') g.style.opacity = g.dataset.emphasis === 'true' ? 1 : emphasis;
      }
    }
    if (!preview) {
      change(zoom, w.level);
      prepare?.();
      trace.schedule();
      if (lock) {
        drawing.scrollLeft = leftScroll;
        drawing.scrollTop = topScroll;
        if (lock.gesture) recentAnchor={lock,left:leftScroll,top:topScroll,at:performance.now()};
      }
    }
    if (previous !== front && restoreFocus) stage.pressed.focus({ preventScroll: true });
    if (!preview && z>=1.16 && z<=1.23 && !layers[SOURCE]) previewSource();
  }
  function mark(n, focus, align, line, variant, prepare) {
    trace.clear();
    recentAnchor=wheelLock=null;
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
    lifetime(layers[0],n);
    lifetime(layers[1],n);
    if (layers[SOURCE]) lifetime(layers[SOURCE],selected[SOURCE]);
    const lock=align?{nodes:selected,dx:0,dy:0,x:extent.width/2,y:extent.height*.45}:null;
    paint(zoom,lock,false,prepare);
    if (focus) active().pressed.focus({ preventScroll: true });
  }
  function captureView() {
    const lock=anchor(null,true);
    return {level:front,id:lock.nodes[front].id,lock,trace:trace.snapshot()};
  }
  function resize(saved=captureView()) {
    cancelAnimationFrame(frame);
    clearTimeout(settle);
    recentAnchor=wheelLock=null;
    extent = measure();
    // A resize may cross the compact layout boundary and replace all SVGs.
    // Rebind by id and preserve the local point, including a long empty rail.
    const layer=active(), n=layer.view.nodes.get(saved.id);
    const lock=saved.level===front && n ? saved.lock : anchor();
    if(lock===saved.lock) {
      lock.nodes=[...selected];
      lock.nodes[front]=n;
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
    drawing.scrollTop = centre*layer.scale-extent.height/2;
    clearBridge();
    const path = layer.paths.get(from+'/'+to);
    bridge = { path,from:layer.buttons.get(from) };
    bridge.from.dataset.sender = '';
    path.dataset.transfer = '';
    layer.buttons.values().next().value.before(path.parentElement);
    return fits;
  }
  function setZoom(value, point, animate = true, useSelection = false) {
    cancelAnimationFrame(frame);
    clearTimeout(settle);
    const next=clamp(value,.20,2);
    // On a short screen a reader may need to lift and spread their
    // fingers again. A fit constraint can put a neighbouring node under
    // that point. Keep the original call if there was no intervening pan.
    const near=l=>l && Math.hypot(point.x-l.x,point.y-l.y)<10;
    let lock=point && (pinch?.lock || (near(wheelLock) && wheelLock));
    const recent=recentAnchor;
    if (point && !lock && recent && performance.now()-recent.at<750 && near(recent.lock) &&
        Math.abs(drawing.scrollLeft-recent.left)<1 && Math.abs(drawing.scrollTop-recent.top)<1) {
      lock={...recent.lock,left:recent.left,top:recent.top};
    }
    if (!lock) lock=anchor(point,!useSelection);
    recentAnchor=wheelLock=null;
    // The next source site can be prepared after a gesture has settled
    // at 116–123%. The saved anchor then predates this lazy layer.
    if (layers[SOURCE] && !lock.nodes[SOURCE]) lock.nodes[SOURCE]=layers[SOURCE].view.locate(lock.nodes[0]);
    // A wheel gesture aimed at a bookmark may refer to a different call,
    // including the other noise expert. Resolve its absolute clock position
    // just once, at the crossover. Zooming back out keeps the current call.
    if (point && next>zoom && layerWeights(next).level!==levels[front] &&
        (front===STACK || front===2 || front===1)) {
      const hit=lock.nodes[front];
      if (hit!==selected[front] && Math.abs(lock.dx)<=hit.width/2 && Math.abs(lock.dy)<=hit.height/2) {
        const position=tree.clock.at(hit.index ?? tree.records.get(hit.focus).first);
        refine(null,position);
        lock={...lock,nodes:[...selected],left:drawing.scrollLeft,top:drawing.scrollTop};
      }
    }
    if (next>1.23 && front!==SOURCE) {
      // Before the animation, instantiate only the site under the pointer.
      // A folded range must first be resolved to its actual call and layer.
      const candidate=lock.nodes[0];
      const fold=candidate.jump||candidate.group;
      if (next>=1.36 && (fold||candidate!==selected[0])) {
        refine(candidate);
        lock=anchor();
        if (point&&!fold) lock=anchor(point,true);
      }
      const n=selected[0];
      const previous=layers[SOURCE];
      if (sourceLayer(n)) {
        if (!selected[SOURCE] || previous!==layers[SOURCE]) selected[SOURCE]=layers[SOURCE].view.locate(n);
        select(layers[SOURCE],selected[SOURCE]);
        lifetime(layers[SOURCE],selected[SOURCE]);
        lock.nodes[SOURCE]=selected[SOURCE];
      }
    }
    target=next;
    if (point) lock.gesture=true;
    if (point && pinch) pinch.lock=lock;
    if (point && !animate && !reduced.matches) {
      if (!pinch) wheelLock=lock;
      paint(target, lock, true);
      settle = setTimeout(() => { wheelLock=null; paint(target,lock); }, 95);
      return;
    }
    if (!animate || reduced.matches || target === zoom) {
      paint(target, lock);
      return;
    }
    const from = zoom, begin = performance.now();
    function tick(now) {
      const f = clamp((now - begin) / 225, 0, 1);
      paint(f === 1 ? target : from + (target - from) * (1 - (1 - f) ** 3), lock, f < 1);
      if (f < 1) frame = requestAnimationFrame(tick);
    }
    frame = requestAnimationFrame(tick);
  }
  function local(x, y) {
    const r = drawing.getBoundingClientRect();
    return { x: x - r.left - drawing.clientLeft, y: y - r.top - drawing.clientTop };
  }
  drawing.addEventListener('wheel', event => {
    if (!event.ctrlKey && !event.metaKey && (drawing.dataset.wheelZoom!=='true' || event.shiftKey)) return;
    if (!event.deltaY) return;
    event.preventDefault();
    const dy = event.deltaY * (event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? extent.height : 1);
    wheelTarget = clamp((wheelTarget??target) * Math.exp(-dy * .003), .20, 2);
    wheelPoint = local(event.clientX, event.clientY);
    cancelAnimationFrame(wheelFrame);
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
    pinch?.events.abort();
    pinch=null;
  }
  function movePinch(event) {
    if (!pinch || event.target!==event.currentTarget || event.touches.length!==2) return;
    if (event.cancelable) event.preventDefault();
    const [a, b] = event.touches;
    const span=distance(a,b);
    if (pinch.last===span) return;
    pinch.last=span;
    setZoom(pinch.zoom * span / pinch.start, pinch.centre, false);
  }
  drawing.addEventListener('touchstart', event => {
    endPinch();
    if (event.touches.length !== 2) return;
    const [a,b]=event.touches;
    if (!drawing.contains(a.target) || !drawing.contains(b.target)) return;
    const events=new AbortController();
    pinch = { events, start:distance(a,b), zoom, centre:local((a.clientX+b.clientX)/2,(a.clientY+b.clientY)/2) };
    // Browsers deliver the entire touch sequence to the original targets.
    // A bookmark can replace both SVGs mid-pinch. In that case touchmove
    // and touchend no longer bubble to the drawing or the document.
    for (const el of new Set([a.target,b.target])) {
      el.addEventListener('touchmove',movePinch,{signal:events.signal,passive:false});
      el.addEventListener('touchend',endPinch,{signal:events.signal});
      el.addEventListener('touchcancel',endPinch,{signal:events.signal});
    }
  }, { signal, passive:true });
  signal.addEventListener('abort', () => { endPinch(); cancelAnimationFrame(frame); cancelAnimationFrame(wheelFrame); clearTimeout(settle); });
  return { mount, mark, resize, captureView, setZoom, fields, previewSource, showTransfer, journey: id => layers[2].view.nodes.get(id),
    annotate:svg=>annotateWire(svg,trace.snapshot()),
    get source() { return layers[SOURCE]?.view; },get instruction() { return selected[SOURCE]; },
    get sheet() {return active().view;},get cursor() {return selected[front];},
    get abstract() { return front===1 || front===2 || front===STACK; }, get level() { return levels[front]; }, get zoom() { return target; } };
}
