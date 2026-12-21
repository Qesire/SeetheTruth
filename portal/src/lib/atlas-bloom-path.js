import { clamp, ease, mix } from './atlas-bloom.js';

// The four atlas renderers use a short, common path vocabulary. Convert
// each run into cubics once. Slot four is always the long rail (or the
// central bend of a direct wire), so a material point can follow a split.
const line=(x,y,a,b)=>[x,y,x+(a-x)/3,y+(b-y)/3,(2*a+x)/3,(2*b+y)/3,a,b];

export function pathSlots(d,gutter=0,rail) {
  let x=0,y=0,index=0,best=-1;
  const parts=[];
  // Arrowheads following a relative moveto are decorations, not route.
  for(const [,op,args] of d.split('m',1)[0].matchAll(/([MVvHCq])([^MVvHCq]+)/g)) {
    const a=args.trim().split(/[ ,]+/).map(Number);
    if(op==='M') { x=a[0]+gutter; y=a[1]; continue; }
    let p;
    if(op==='C') p=[x,y,a[0]+gutter,a[1],a[2]+gutter,a[3],a[4]+gutter,a[5]];
    else if(op==='q') p=[x,y,x+a[0]*2/3,y+a[1]*2/3,x+(2*a[0]+a[2])/3,y+(2*a[1]+a[3])/3,x+a[2],y+a[3]];
    else if(op==='H') p=line(x,y,a[0]+gutter,y);
    else p=line(x,y,x,op==='v'?y+a[0]:a[0]);
    const isRail=rail && x===rail[0]+gutter && p[6]===x && Math.abs(y-rail[1])<.01;
    const length=isRail?Infinity:op==='C'?1e8:Math.hypot(p[6]-x,p[7]-y);
    if(length>best) { best=length; index=parts.length; }
    parts.push(p);
    x=p[6]; y=p[7];
  }
  if(parts.length===9) index=4;
  const first=parts[0],last=parts.at(-1);
  const before=line(first[0],first[1],first[0],first[1]);
  const after=line(last[6],last[7],last[6],last[7]);
  return Array.from({length:9},(_,i)=>parts[index+i-4] || (i<4?before:after));
}

export function slots(layer,key) {
  const edge=layer.wires.get(key);
  if (!edge) return;
  return edge.slots??=pathSlots(edge.shaft.getAttribute('d'),layer.view.gutter,
    edge.shaft.dataset.rail?.split(' ').map(Number));
}

export function along(parts,{slot,t}) {
  const p=parts[slot],u=1-t;
  const at=i=>p[i]*u**3+3*p[i+2]*u*u*t+3*p[i+4]*u*t*t+p[i+6]*t**3;
  return {x:at(0),y:at(1)};
}

export function nearest(parts,x,y) {
  let slot=4,t=0,distance=Infinity;
  function sample(i,u) {
    const p=along(parts,{slot:i,t:u});
    const d=(p.x-x)**2+(p.y-y)**2;
    if(d<distance) { slot=i; t=u; distance=d; }
  }
  for (const [i,p] of parts.entries()) {
    if (p[0]===p[6] && p[1]===p[7]) continue;
    if(p[0]===p[6]&&p[0]===p[2]&&p[0]===p[4]) {
      sample(i,Math.max(0,Math.min(1,(y-p[1])/(p[7]-p[1]))));
    } else for(let j=0;j<=12;j++) sample(i,j/12);
  }
  if (distance>1e-8) for(let delta=1/24;delta>1e-6;delta/=2) {
    const start=t;
    sample(slot,Math.max(0,start-delta));
    sample(slot,Math.min(1,start+delta));
  }
  return {slot,t};
}

// Keep the exact common spine for a read with a witness. Local reads are
// born inside their parent, using the same map as their two pin boards.
// A read revealed between unrelated parents has no invented shared trunk.
export function startPath(branch,route,common) {
  const {a,b}=branch;
  const point=(item,x,y)=>[item.x+(x-item.n.x)*item.sx,item.y+(y-item.n.y-item.n.height/2)*item.sy];
  const start=point(a,route[0][0],route[0][1]),end=point(b,route[8][6],route[8][7]);
  if(common) return {parts:common,start,end,
    direct:common[0][0]===common[4][0] && common[8][6]===common[4][6]};
  if(!branch.internal) {
    const [x,y]=start,[u,v]=end;
    const mid=(y+v)*.5;
    const parts=Array.from({length:9},(_,i)=>i<4?line(x,y,x,y):i>4?line(u,v,u,v):[x,y,x,mid,u,mid,u,v]);
    return {parts,start,end};
  }
  const parts=route.map(p=>p.map((value,j)=>j%2?
    a.y+(value-a.n.y-a.n.height/2)*a.sy:a.x+(value-a.n.x)*a.sx));
  return {parts,start,end};
}

const round=x=>Math.round(x*100)/100;

// Keep a long track in the channel that it will occupy at full detail.
// Interpolating x alone can drag a rail right across Q while Q and K
// separate. First identify the bounding banks, then use their moving
// edges. A rail explicitly held under the cursor is never displaced.
export function channel(items,rail,gutter=0) {
  let [x,start,end]=rail.split(' ').map(Number);
  x+=gutter;
  const left=[],right=[];
  for(const item of items.values()) {
    const {n}=item;
    if(n.y>=end || n.y+n.height<=start) continue;
    const gap=Math.abs(n.x-x)-n.width/2;
    if(gap<0) continue;
    (n.x<x?left:right).push({item,gap});
  }
  return {left,right,compact:!!gutter};
}

// Long paths turn in slots 2 and 6. The three-layer view goes
// straight from the side of a node to the rail in slots 3 and 5.
function railWeight(slot,j,compact) {
  if(compact) return slot===3?j/6:slot===5?1-j/6:0;
  if(slot===2) return j/6;
  if(slot===6) return 1-j/6;
  return slot===3 || slot===5 ? 1 : 0;
}

// Reconstruct the fine elbows at the child ports inside their old
// envelopes. Holding a coarse elbow until the last frame would connect
// a pin to the edge of the old parent through a newly revealed sibling.
function childRoute(wire) {
  const {a,b,from,to}=wire;
  const {start,end,parts}=from;
  const mid=(parts[4][0]+parts[4][6])/2;
  const y1=start[1]+a.sy*(to[4][1]-to[0][1]);
  const y2=end[1]+b.sy*(to[4][7]-to[8][7]);
  return to.map((coords,i)=>{
    if(i===4) return line(mid,y1,mid,y2);
    const first=i<4,p=first?start:end,item=first?a:b;
    const k=first?0:8,m=first?0:6;
    return coords.map((c,j)=>{
      if(j%2) return p[1]+(c-to[k][m+1])*item.sy;
      const local=p[0]+(c-to[k][m])*item.sx;
      const side=mid+(c-to[4][0])*item.sx;
      return mix(local,side,railWeight(i,j,wire.channel.compact));
    });
  });
}

// Opposite banks can overlap in x during a split. Only then, solve the
// available horizontal interval at each moving top and bottom edge. Keep
// all y samples until the banks separate so a bend can fade continuously.
function detour(banks,track,low,high,first,last,pull) {
  if(last<=first || !pull) return;
  const rows=[],ys=[first,last];
  for(const left of [true,false]) for(const bank of left?banks.left:banks.right) {
    const {item,edge}=bank;
    const blocks=left?edge>low:edge<high;
    const {pos,n}=item,h=pos.sy*n.height/2;
    const top=pos.y-h,bottom=pos.y+h;
    if(blocks) rows.push({top,bottom,edge,left});
    if(top>first&&top<last) ys.push(top);
    if(bottom<last&&bottom>first) ys.push(bottom);
  }
  if(!rows.length) return;
  ys.sort((a,b)=>a-b);
  const points=[];
  for(const y of ys) {
    let lo=low,hi=high;
    for(const r of rows) {
      // A narrow gap between successive rows may require a nearly
      // horizontal turn. Taper the constraint instead of switching it off.
      const gap=Math.max(0,r.top-y,y-r.bottom)*28;
      if(r.left) lo=Math.max(lo,r.edge-gap);
      else hi=Math.min(hi,r.edge+gap);
    }
    const x=round(mix(track,lo<=hi?clamp(track,lo,hi):(lo+hi)/2,pull));
    if(points.length>1&&points.at(-1).x===x&&points.at(-2).x===x) points.pop();
    points.push({x,y:round(y)});
  }
  return points;
}

export function shiftRail(wire,a,b,u,gutter) {
  const {left,right}=wire.channel;
  const pull=wire.trunk?ease(0,.1,u):1;
  const seed=wire.seed??=childRoute(wire),raw=wire.from.parts;
  const base=pull===1?seed:pull===0?raw:raw.map((s,i)=>s.map((v,j)=>mix(v,seed[i][j],pull)));
  const from=base[4],end=b.x+wire.to[4][0]*b.s;
  const top=mix(a.x+from[0]*a.s,end,u),bottom=mix(a.x+from[6]*a.s,end,u);
  const x=(top+bottom)/2;
  let lo=gutter,hi=Infinity;
  for(const bank of left) {
    const {item:{pos,n},gap}=bank;
    bank.edge=pos.x+(n.width/2+Math.min(gap,7))*pos.sx;
    lo=Math.max(lo,bank.edge);
  }
  for(const bank of right) {
    const {item:{pos,n},gap}=bank;
    bank.edge=pos.x-(n.width/2+Math.min(gap,7))*pos.sx;
    hi=Math.min(hi,bank.edge);
  }
  const room=hi-lo;
  const track=room>=0?clamp(x,lo,hi):Math.max(gutter,(lo+hi)/2);
  // A new long read can start as a diagonal cubic. Pull both ends to
  // the same track. Translating the whole cubic by the first endpoint's
  // offset can sweep the second endpoint right across the time ruler.
  let bends;
  if(room<0 && pull===1) {
    const at=i=>mix(a.y+from[i]*a.s,b.y+wire.to[4][i]*b.s,u);
    bends=detour(wire.channel,track,Math.max(gutter,hi),lo,at(1),at(7),wire.trunk?ease(.1,.12,u):1);
  }
  return {base,bends,compact:wire.channel.compact,
    head:bends?bends[0].x-top:(track-top)*pull,
    tail:bends?bends.at(-1).x-bottom:(track-bottom)*pull};
}

// Once two adjacent children have left their enclosure, a direct read
// exits at their ports. Release the horizontal offset of the old shared
// pin progressively to avoid an S bend back to the parent's old centre.
export function releasePin(from,a,u) {
  const amount=a.s*(1-u)*ease(.035,.48,u);
  return {direct:true,head:(from.start[0]-from.parts[0][0])*amount,
    tail:(from.end[0]-from.parts[8][6])*amount};
}

// A convex combination of corresponding Bézier control points is also
// the same combination of every point at parameter t on the two curves.
export function drawPath({parts:raw,start,end},to,outer,inner,u,{base:from=raw,bends,compact=false,head=0,tail=0,direct=false}={}) {
  const k=outer.s*(1-u),l=inner.s*u;
  const x=outer.x*(1-u)+inner.x*u,y=outer.y*(1-u)+inner.y*u;
  // The coarse shaft terminates at the enclosing bubble. Bridge the
  // remaining distance to each child pin while they are still inside.
  // The two short curves shrink to zero at the fine projection.
  const sx=round(x+start[0]*k+to[0][0]*l),sy=round(y+start[1]*k+to[0][1]*l);
  const ex=round(x+end[0]*k+to[8][6]*l),ey=round(y+end[1]*k+to[8][7]*l);
  let d='M'+sx+' '+sy;
  function join(ax,ay,bx,by) {
    if(ax===bx && ay===by) return;
    const mid=round((ay+by)/2);
    d+='C'+ax+' '+mid+' '+bx+' '+mid+' '+bx+' '+by;
  }
  for(let i=0;i<9;i++) {
    if(i===4 && bends) {
      for(let v=1;v<bends.length;v++) {
        const a=bends[v-1],b=bends[v];
        if(a.x===b.x) d+='V'+b.y;
        else join(a.x,a.y,b.x,b.y);
      }
      continue;
    }
    const p=from[i],q=to[i];
    // The central rail and both elbows move together. A journey may
    // start with a vertical leg in slot 2 or 6, so taper the displacement
    // across that leg without flattening its original y coordinates.
    function offset(j) {
      if(i===4) return j<4?head:tail;
      if(direct) return i<4?head:tail;
      return (i<4?head:tail)*railWeight(i,j,compact);
    }
    const at=j=>round((j%2?y:x+offset(j))+p[j]*k+q[j]*l);
    if (!i) join(sx,sy,at(0),at(1));
    const vertical=p[0]===p[6] && q[0]===q[6] && offset(0)===offset(6);
    if(vertical && p[1]===p[7] && q[1]===q[7]) continue;
    if(vertical) d+='V'+at(7);
    else if(p[1]===p[7] && q[1]===q[7]) d+='H'+at(6);
    else d+='C'+at(2)+' '+at(3)+' '+at(4)+' '+at(5)+' '+at(6)+' '+at(7);
  }
  join(round(x+from[8][6]*k+to[8][6]*l+(direct?tail:0)),round(y+from[8][7]*k+to[8][7]*l),ex,ey);
  return d;
}
