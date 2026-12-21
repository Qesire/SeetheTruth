// A coarse grouping by modality and one by mathematical operation need
// not be nested. A straight interpolation of their rectangles can make
// a later read appear above its write, or let two captions pass through
// one another. Solve the intervals at projection time, not on every frame.
//
// In normalized coordinates r = u*s1 / ((1-u)*s0 + u*s1), all four sides
// of a moving box are affine in r. Camera pan cancels in every difference.
function bounds(item) {
  const {n,x,y,sx,sy}=item, w=n.width*sx/2,h=n.height*sy/2;
  return [x-w,x+w,y-h,y+h,n.x-n.width/2,n.x+n.width/2,n.y,n.y+n.height];
}

function intersection(a,b) {
  let lo=0,hi=1;
  for(let k=0;k<4;k++) {
    const l=k%2?b:a,r=k%2?a:b,i=k&2;
    const start=l[i+1]-r[i],end=l[i+5]-r[i+4];
    if(start<=0 && end<=0) return 0;
    if(start<=0) lo=Math.max(lo,start/(start-end));
    if(end<=0) hi=Math.min(hi,start/(start-end));
    if(hi<=lo) return 0;
  }
  return hi;
}

function ordered(a,b) {
  const gap=b.box[2]-a.box[3],end=b.box[6]-a.box[7];
  if(gap>=0 || end<=0) return 0;
  return gap/(gap-end);
}

export function schedule(items,wires,focus) {
  const list=Array.from(items.values());
  const pivot=items.get(focus?.id)?.parent;
  for (const item of list) {
    item.box=bounds(item);
    item.after=0;
  }
  function defer(a,b,r) {
    if(r<=0) return;
    // Keep the focused port continuously visible. Where possible reveal
    // the producer first. A delayed child still starts on its own path.
    const item=b.n===focus || (a.parent!==b.parent && b.parent===pivot && a.n!==focus)?a:b;
    item.after=Math.max(item.after,r);
  }
  for(const wire of wires.values()) {
    const {a,b}=wire;
    wire.after=ordered(a,b);
    defer(a,b,wire.after);
  }
  for(let i=0;i<list.length;i++) {
    const a=list[i];
    for(let j=i+1;j<list.length;j++) {
      const b=list[j];
      if(a.group===b.group) continue;
      const r=intersection(a.box,b.box);
      if(r) defer(a,b,r);
      // The completion offsets within one row also encode evaluation
      // order. A previous input in the source view is already available.
      if(a.n.origin || b.n.origin) continue;
      const start=b.y-a.y,end=b.n.y+b.n.height/2-a.n.y-a.n.height/2;
      if(start*end<0) defer(end>0?a:b,end>0?b:a,start/(start-end));
    }
  }
}

export function normalized(outer,inner,u) {
  return u*inner.s/((1-u)*outer.s+u*inner.s);
}
