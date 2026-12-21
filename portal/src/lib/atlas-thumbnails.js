import { moduleAddress } from './atlas-location.js';

const ns = 'http://www.w3.org/2000/svg';

// Coordinates are CSS pixels in the visual viewport. Scrollbar gutters, the
// page scroll and the root inspector all clip the drawing independently.
export function clipBox(element, size) {
  const box = element.getBoundingClientRect(), screen = window.visualViewport;
  const x = box.left + element.clientLeft, y = box.top + element.clientTop;
  const left = screen?.offsetLeft || 0, top = screen?.offsetTop || 0;
  return {
    left: Math.max(x,left), top: Math.max(y,top),
    right: Math.min(x+(size?.width ?? element.clientWidth),left+(screen?.width ?? innerWidth)),
    bottom: Math.min(y+(size?.height ?? element.clientHeight),top+(screen?.height ?? innerHeight)),
  };
}

export function intersects(r, b) {
  // A fractional sliver left by a transform may have no visible pixels.
  return Math.min(r.right,b.right)-Math.max(r.left,b.left)>=1 &&
    Math.min(r.bottom,b.bottom)-Math.max(r.top,b.top)>=1;
}

export const bodyOf = node => node.querySelector('[data-body],rect') || node;
const directions = (r,b) => (r.bottom<=b.top?'↑':r.top>=b.bottom?'↓':'')+
  (r.right<=b.left?'←':r.left>=b.right?'→':'');

// Reuse the original geometry and labels, including the real connector
// pitch. No duplicate ids, hot spots, selected state or tab stops in a copy.
export function miniNode(layer,id) {
  const node = layer.buttons.get(id);
  if (node instanceof HTMLElement) {
    const title = document.createElement('strong');
    title.className = 'af-mini-title';
    title.dataset.model = node.dataset.model || '';
    const name=document.createElement('span'), summary=document.createElement('small');
    name.textContent=node.getAttribute('aria-label').replace('：',' · ');
    summary.textContent=node.querySelector('[data-block="summary"]')?.textContent.trim() || '';
    title.append(name,summary);
    return title;
  }
  const svg = document.createElementNS(ns,'svg');
  const copy = node.cloneNode(true);
  copy.querySelectorAll('title,[data-halo]').forEach(el=>el.remove());
  const b = bodyOf(node).getBBox(), transforms = node.transform.baseVal;
  const pos = transforms.numberOfItems ? transforms.getItem(0).matrix : null;
  const dx = pos?.e || 0, dy = pos?.f || 0;
  svg.setAttribute('viewBox',[b.x+dx-5,b.y+dy-9,b.width+10,b.height+18].join(' '));
  svg.setAttribute('font-family',layer.svg.getAttribute('font-family') || 'system-ui');
  svg.setAttribute('aria-hidden','true');
  svg.append(copy);
  for (const port of layer.contacts.get(id)||[]) {
    for(let p=port; p; p=p.nextElementSibling) {
      if (p!==port && (p.getAttribute('pointer-events')!=='none'||p.getAttribute('transform')!==port.getAttribute('transform'))) break;
      svg.append(p.cloneNode(true));
    }
  }
  for(const el of svg.querySelectorAll('*')) {
    for(const key of el.getAttributeNames()) if (/^(data-|aria-|role|id|tabindex|class|style)/.test(key)) el.removeAttribute(key);
  }
  return svg;
}

function place(b,r,w,h,obstacles,point,rail,placed,split) {
  const pad=7, x1=b.left+pad, x2=b.right-w-pad, y1=b.top+pad, y2=b.bottom-h-pad;
  const candidates=[];
  // Leave a visible channel beside a rail, even when it hugs the frame.
  // Keep the original corners as fallbacks for dense layouts.
  const xs=[x1,x2,(x1+x2)/2];
  if (rail) for (const x of [rail.x-w-12,rail.x+12]) if (x1<x && x<x2) xs.push(x);
  for (const x of xs) for (const y of [y1,y2,(y1+y2)/2]) {
    if (split && y!==(r.bottom<=b.top ? y1 : y2)) continue;
    // Even when the page clips most of the canvas, leave an opposite
    // corner free for a second off-screen endpoint.
    if (x!==x1 && x!==x2 && (y1+h+3>y2 || (y!==y1 && y!==y2))) continue;
    if (placed.some(p=>x<p.right+3 && x+w>p.left-3 && y<p.bottom+3 && y+h>p.top-3)) continue;
    const area=obstacles.reduce((s,o)=>s+Math.max(0,Math.min(x+w,o.right+6)-Math.max(x,o.left-6))*
      Math.max(0,Math.min(y+h,o.bottom+6)-Math.max(y,o.top-6)),0);
    const nearPointer=point&&point.x>x-28&&point.x<x+w+28&&point.y>y-25&&point.y<y+h+25;
    const overRail=rail && x<rail.x+6 && x+w>rail.x-6 && y<rail.end && y+h>rail.start;
    const dist=Math.hypot(x+w/2-(r.left+r.width/2),y+h/2-(r.top+r.height/2));
    const wrongEdge = (r.top>=b.bottom && y!==y2)||(r.bottom<=b.top && y!==y1) ||
      (r.left>=b.right && x!==x2)||(r.right<=b.left && x!==x1);
    candidates.push({left:x,top:y,right:x+w,bottom:y+h,cost:dist+area*50+(nearPointer?1e6:0)+
      (overRail?4e6:0)+(wrongEdge?1200:0)});
  }
  return candidates.sort((a,b)=>a.cost-b.cost)[0];
}

// Two measurements per traced edge. Never walk the entire graph on scroll.
export function previews(container,layer,edge,box,point) {
  const width=box.right-box.left, height=box.bottom-box.top;
  if (width<120 || height<65) { container.replaceChildren(); return; }
  const entries=['from','to'].map(side=>{
    const id=edge[side], node=layer.buttons.get(id);
    const rect=bodyOf(node).getBoundingClientRect();
    return {side,id,node,rect,visible:intersects(rect,box)};
  });
  const obstacles=entries.filter(t=>t.visible).map(t=>t.rect);
  const placed=[];
  let rail;
  if (layer.view && obstacles.length<2) {
    // Project cached coordinates. Avoid DOM reads for unrelated nodes.
    const m=layer.svg.getScreenCTM();
    if(edge.shaft.dataset.rail) {
      const [x,a,b]=edge.shaft.dataset.rail.split(' ').map(Number);
      const path=edge.shaft.getScreenCTM();
      rail={x:path.e+x*path.a,start:path.f+a*path.d,end:path.f+b*path.d};
    }
    for (const n of layer.view.nodes.values()) {
      const top=m.f+n.y*m.d, bottom=top+n.height*m.d;
      if (bottom<=box.top || top>=box.bottom) continue;
      const left=m.e+(n.x-n.width/2)*m.a, right=left+n.width*m.a;
      if (right>box.left && left<box.right) obstacles.push({left,top,right,bottom});
    }
  }
  const small=height<360||width<580;
  const w=Math.min(small?172:222, Math.floor((width-22)/2)), h=Math.min(small?96:125, Math.floor(height-14));
  // Endpoints on opposite sides of the time window must keep their order.
  const split=height>=2*h+18 && entries.some(e=>e.rect.bottom<=box.top) && entries.some(e=>e.rect.top>=box.bottom);
  for(const {side,id,node,rect,visible} of entries) {
    const n=layer.view?.nodes.get(id);
    let button=container.querySelector('[data-preview="'+side+'"]');
    if (visible) { button?.remove(); continue; }
    if (!button) {
      button=document.createElement('button');
      button.type='button';
      button.className='af-mini';
      button.dataset.preview=side;
      button.dataset.endpoint=id;
      const label=node.getAttribute('aria-label') || id;
      const parent=!n && layer.buttons.get(node.dataset.parentId);
      const location=n ? moduleAddress(layer.tree,layer.view,n) : {
        area:node.dataset.kind==='shared'?'跨模型共同问题':node.dataset.kind==='model'?'模型入口':
          (node.dataset.model==='h3'?'H3':'Wan')+' · '+(node.dataset.kind==='topic'?
            parent?.getAttribute('aria-label')?.split('：').at(-1)||'讲义':'计算阶段'),
        context:'根图谱',
      };
      button.title='定位到'+location.context+' · '+location.area+' · '+label;
      button.setAttribute('aria-label',button.title);
      const head=document.createElement('span'), context=document.createElement('span');
      const address=document.createElement('span');
      head.className='af-mini-head';
      context.textContent=location.context;
      head.append(document.createElement('span'),context);
      address.dataset.location='';
      address.textContent=location.area;
      button.append(head,address,miniNode(layer,id));
      container.append(button);
    }
    const p=place(box,rect,w,h,obstacles,point,rail,placed,split);
    placed.push(p);
    const badge=!n?'定位':n.row?'序号 '+(n.index+1):layer.view.kind==='source'?
      (n.origin?'已备':'#'+n.tick):'τ '+(n.tick+1);
    const caption=directions(rect,box)+'  '+(side==='from'?'起点':'终点')+' · '+badge;
    const tag=button.firstChild.firstChild;
    if(tag.textContent!==caption) tag.textContent=caption;
    Object.assign(button.style,{left:p.left+'px',top:p.top+'px',width:w+'px',height:h+'px'});
  }
}
