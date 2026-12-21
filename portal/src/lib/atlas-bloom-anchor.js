import { centre, correspondence, fraction, sequence } from './atlas-bloom.js';
import { slots, along, nearest, startPath } from './atlas-bloom-path.js';

export function bodyAt(layer,x,y,fallback) {
  let hit=fallback,best=Infinity;
  for(const n of layer.view.nodes.values()) {
    const dx=Math.abs(x-n.x)-n.width/2,dy=Math.abs(y-centre(n))-n.height/2;
    if(dx<=0 && dy<=0) return n;
    const d=Math.max(0,dx)**2+Math.max(0,dy)**2*2.89;
    if(d<best) { best=d; hit=n; }
  }
  return hit;
}

export function focusOf(lock,outer,inner) {
  const p=fraction(lock,outer),q=fraction(lock,inner);
  return {
    parent:lock.nodes[outer],child:lock.nodes[inner],
    px:lock.inside?p.fx:0,py:lock.inside?p.fy:0,
    fx:lock.inside?q.fx:0,fy:lock.inside?q.fy:0,
    trunk:lock.wireKeys?.[outer]||lock.pinKeys?.[outer],
    wire:lock.wireKeys?.[inner]||lock.pinKeys?.[inner],
  };
}

// Save a parametric point on the read, independently of whether the read
// is pinned. A position bookmark is a leader line, never a data dependency.
export function readAt(layer,key,x,y) {
  const edge=layer.wires.get(key);
  if (!edge || edge.shaft.hasAttribute('data-leader')) return;
  const route=slots(layer,key);
  const at=nearest(route,x,y);
  const p=along(route,at);
  return {key,at,dx:x-p.x,dy:y-p.y};
}

// Adjacent projections can share a trunk with several branches. Preserve
// the chosen branch on a return trip, including a visit to the source site.
export function projectReads(lock,layers) {
  if(!lock.read && !lock.pin) return;
  const maps=new Map();
  function lookup(i,j) {
    if(!maps.has(i)) maps.set(i,correspondence(layers[j].tree,layers[i].view,layers[j].view,focusOf(lock,i,j)));
    return maps.get(i);
  }
  function project(key,start,previous) {
    const keys=[];
    if(!layers[start]?.wires.has(key)) return keys;
    keys[start]=key;
    const level=sequence.indexOf(start);
    for(let k=level;k>0;k--) {
      const i=sequence[k-1],j=sequence[k];
      const wire=lookup(i,j).wires.get(keys[j]);
      if(!wire?.trunk) break;
      keys[i]=wire.keys.has(previous?.[i])?previous[i]:wire.trunk;
    }
    for(let k=level;k<sequence.length-1;k++) {
      const i=sequence[k],j=sequence[k+1];
      if(!layers[j]) break;
      const candidates=lookup(i,j).trunks.get(keys[i]);
      if(!candidates?.length) break;
      const n=lock.nodes[j].id;
      keys[j]=candidates.includes(previous?.[j])?previous[j]:
        candidates.find(k=>k.split('/').includes(n))||candidates[0];
    }
    return keys;
  }
  if(lock.pin) {
    lock.pinKeys=project(lock.pin.key,lock.pin.layer,lock.pinKeys);
    lock.pinChoices=lock.pinKeys.map((key,i)=>{
      const outer=sequence[sequence.indexOf(i)-1];
      if(outer==null || !lock.pinKeys[outer]) return [key];
      return lookup(outer,i).trunks.get(lock.pinKeys[outer])||[key];
    });
  }
  if(!lock.read) return;
  const {key,layer,at,dx,dy}=lock.read;
  lock.wireKeys=project(key,layer,lock.wireKeys);
  lock.points=lock.wireKeys.map((k,i)=>{
    const pos=along(slots(layers[i],k),at);
    return {x:pos.x+dx,y:pos.y+dy};
  });
  // If this read becomes internal there is no parent rail. Follow the
  // compressed segment to its last visible position inside the bubble.
  const k=sequence.findIndex(i=>lock.wireKeys[i]);
  if(k>0) {
    const i=sequence[k-1],j=sequence[k];
    const wire=lookup(i,j).wires.get(lock.wireKeys[j]);
    if(wire?.internal) {
      const p=along(startPath(wire,slots(layers[j],wire.key)).parts,at);
      lock.points[i]={x:p.x+dx,y:p.y+dy};
    }
  }
}
