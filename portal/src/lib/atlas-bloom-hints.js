import { centre, ease } from './atlas-bloom.js';
import { signals } from './atlas-wires.js';
import { add as append } from './atlas-bloom-view.js';

const round=n=>Math.round(n*100)/100;

// Rest between levels without rewinding the animation. The live coarse
// bubble holds a small preview of its own next operations. The parent
// handles the preview hit, so it adds no duplicate tab stops.
// No new labels or text measurements are needed. At the other end, only
// the fine nodes are live and their common enclosing outline remains.
function thumbnail(outer,inner,g,hits) {
  const p=g.parent,body=outer.buttons.get(p.id);
  const x=outer.view.gutter?p.x-outer.view.gutter:0;
  const y=outer.view.gutter?p.y:0;
  const group=append(body,'g',{'data-sprout':p.id,'aria-hidden':'true','pointer-events':'none'});
  const stroke=body.getAttribute('color')||'#426171';
  const {sx:kx,sy:ky,dx,dy}=g.preview;
  const midX=x-p.x+dx,midY=y-p.y+dy;
  group.style.transformOrigin=`${x}px ${y-p.y+g.preview.y}px`;
  const at=n=>[midX+n.x*kx,midY+centre(n)*ky,n.width*kx,n.height*ky];
  const lines=[];
  for(const wire of g.local||[]) {
    const [a,b,,c]=at(wire.a.n),[d,e,,f]=at(wire.b.n);
    const m=round((b+e)/2);
    lines.push(`M${round(a)} ${round(b+c/2)}V${m}H${round(d)}V${round(e-f/2)}`);
  }
  if(lines.length) append(group,'path',{d:lines.join(''),fill:'none',stroke,'stroke-width':.92});
  const targets=[];
  hits.set(p.id,targets);
  for(const n of g.children) {
    const [cx,cy,width,height]=at(n);
    const button=inner.buttons.get(n.id);
    const shape=button.querySelector('[data-body],rect');
    const path=shape.getAttribute('d');
    const signal=inner.adjacent.get(n.id)?.find(e=>e.from===n.id)?.g.dataset.signal;
    const key=signals[signal];
    const ink=key?.[0]||button.getAttribute('color')||stroke;
    const attrs={fill:ink,'fill-opacity':.23,stroke:ink,'data-sprout-step':n.id,
      'stroke-width':Math.min(.96,height*.25),'vector-effect':'non-scaling-stroke'};
    targets.push({n,x:p.x+cx-x,y:p.y+cy-y,width,height});
    if(path) append(group,'path',{...attrs,d:path,transform:`translate(${cx} ${cy-height/2}) scale(${kx} ${ky})`});
    else append(group,'rect',{...attrs,x:cx-width/2,y:cy-height/2,width,height,rx:Math.min(height/2,3.5)});
    if(key?.[2].length===1 && width>=11 && height>=8) {
      append(group,'text',{x:cx,y:cy+2.7,'text-anchor':'middle','font-size':8,'font-weight':700,fill:ink}).textContent=key[2];
    }
  }
  body.setAttribute('data-peek','');
  return group;
}
function boundary(host,outer,g) {
  const color=outer.buttons.get(g.parent.id).getAttribute('color')||'#38656b';
  return append(host,'rect',{'data-family-of':g.parent.id,fill:color,stroke:color,
    x:g.l-6,y:g.t-5,width:g.r-g.l+12,height:g.b-g.t+10,rx:14,'fill-opacity':.045,'stroke-width':1.45});
}

export function hints(outer,inner,plan,opening) {
  const root=opening?outer.svg:inner.svg;
  const items=[],hits=new Map();
  let shells,ready=false;
  if(opening) {
    for(const wire of plan.wires.values()) if(wire.a.group===wire.b.group) {
      (wire.a.group.local??=[]).push(wire);
    }
  } else {
    shells=append(root,'g',{'data-families':'','pointer-events':'none','aria-hidden':'true'});
    root.querySelector('[data-fields]')?.after(shells);
  }
  for(const g of plan.groups.values()) {
    if(g.children.length<2) continue;
    if(opening && !g.preview) continue;
    if(opening) items.push(thumbnail(outer,inner,g,hits));
    else boundary(shells,outer,g);
  }
  function show(t) {
    const strength=opening?ease(0,.22,t):1-ease(.82,1,t);
    if(opening) {
      if(ready!==(strength>.55)) {
        ready=!ready;
        root.toggleAttribute('data-peeking',ready);
      }
      root.style.setProperty('--peek',strength*(1-ease(.22,.37,t)));
      root.style.setProperty('--sprout-scale',.48+.52*ease(0,.55,strength));
      root.style.setProperty('--sub',Math.max(0,1-1.7*strength));
      root.style.setProperty('--raise',(-4*strength)+'px');
    } else shells.style.opacity=.7*strength;
  }
  function hit(id,x,y) {
    if(!ready) return;
    for(const p of hits.get(id)||[]) {
      const fx=(x-p.x)/p.width,fy=(y-p.y)/p.height;
      if(Math.abs(fx)<=.5 && Math.abs(fy)<=.5) return {fx,fy,n:p.n,site:inner.view.site?.key};
    }
  }
  function remove() {
    root.removeAttribute('data-peeking');
    for(const item of items) {
      item.parentNode.removeAttribute('data-peek');
      item.remove();
    }
    shells?.remove();
    for(const key of ['--peek','--sub','--raise','--sprout-scale']) root.style.removeProperty(key);
  }
  return {show,remove,hit,outer,inner,opening};
}
