import test from 'node:test';
import assert from 'node:assert/strict';
import { executionTree, projectExecution } from '../src/lib/atlas-execution.js';
import { projectMathematics, mathAt } from '../src/lib/atlas-projection.js';
import { drawFigure } from '../src/lib/atlas-figure.js';
import { drawMicro } from '../src/lib/atlas-micro-figure.js';
import { instructions } from '../src/lib/atlas-instructions.js';
import { stackMap } from '../src/lib/atlas-stack-map.js';
import { continuityWindow } from '../src/lib/atlas-continuity.js';
import { valueLife } from '../src/lib/atlas-values.js';
import { lifeBand } from '../src/lib/atlas-lifespan.js';
import { layerWeights } from '../src/lib/atlas-math.js';
import { centre, correspondence, depthAt, interpolateDepth, levels, paper, place, pose, sequence } from '../src/lib/atlas-bloom.js';
import { normalized } from '../src/lib/atlas-bloom-order.js';
import { along, nearest, pathSlots, startPath, drawPath, shiftRail, releasePin, channel } from '../src/lib/atlas-bloom-path.js';

const tolerance=1e-6;
function close(x,y) { assert.ok(Math.abs(x-y)<tolerance,`${x} != ${y}`); }

function projections(tree,id,small,variant) {
  const n=tree.records.get(id);
  const stack=stackMap(tree),wide=continuityWindow(tree),math=projectMathematics(tree);
  const ops=projectExecution(tree,new Set(n.parents),id);
  const code=instructions(tree,id,variant);
  drawFigure(tree,math,{small});
  drawFigure(tree,ops,{small});
  drawMicro(tree,code,{small});
  return {
    views:[stack,wide,math,ops,code],
    chain:[stack.locate(n),wide.locate(n),mathAt(math,n),ops.nodes.get(id),code.locate(n)],
  };
}

test('zoom depth has stable interactive ends and travels through every intermediate projection in reverse too',()=>{
  let prior=-1;
  for(let i=200;i<=2000;i++) {
    const z=i/1000,d=depthAt(z),stage=Math.round(d);
    assert.equal(levels[sequence[stage]],layerWeights(z).level);
    assert.ok(d>=prior-1e-10);
    assert.ok(d-stage<=.220001 && stage-d<=.180001);
    prior=d;
  }
  const stops=[.2,.38,.62,1,1.54];
  assert.deepEqual(stops.map(depthAt),[0,1,2,3,4]);
  for(const a of [0,.1,1.17,2.9,3.2,4]) for(const b of [0,.86,2,3.22,4]) {
    close(interpolateDepth(a,b,0),a); close(interpolateDepth(a,b,1),b);
    for(let k=0;k<=100;k++) close(interpolateDepth(a,b,k/100),interpolateDepth(b,a,1-k/100));
  }
});

test('cursor fractions survive every host, scale, paper edge and scroll commit',()=>{
  const extent={width:947,height:688,outerWidth:967};
  for(const model of ['h3','wan']) for (const small of [true,false]) {
    const t=executionTree(model,2,20);
    const {chain,views}=projections(t,'q',small);
    for(let i=0;i<4;i++) for(const [fx,fy] of [[0,0],[-.48,-.33],[.44,.49],[.5,-.5]]) {
      const parent=chain[i],child=chain[i+1];
      const lock={nodes:chain,x:fx>0?15.25:910.5,y:fy>0?23:645.75,fx,fy,inside:true,precise:true};
      const m=correspondence(t,views[i],views[i+1],{parent,child,fx,fy});
      const layer={width:805,height:1720};
      const a=pose(lock,i,layer,extent,.817),b=pose(lock,i+1,layer,extent,1.247);
      const end=paper(b,layer,extent);
      assert.ok(end.left===0 || end.width>=end.left+extent.outerWidth);
      assert.ok(end.height>=end.top+extent.height);
      assert.ok(Number.isInteger(end.left) && Number.isInteger(end.top));
      for(const item of m.items.values()) {
        const [l,r,top,bottom]=item.box,p=item.parent;
        assert.ok(l>=p.x-p.width/2-tolerance && r<=p.x+p.width/2+tolerance,p.id);
        assert.ok(top>=p.y-tolerance && bottom<=p.y+p.height+tolerance,p.id);
      }
      for(let k=0;k<=20;k++) {
        const p=place(m.items.get(child.id),a,b,k/20);
        close(p.x+fx*child.width*p.sx,lock.x);
        close(p.y+fy*child.height*p.sy,lock.y);
      }
    }
  }
});

function checkOrder(t,outer,inner,parent,child) {
  const map=correspondence(t,outer,inner,{parent,child,fx:.19,fy:-.21});
  assert.equal(map.items.get(child.id).after,0);
  assert.equal(map.items.size,inner.nodes.size);
  assert.equal(map.wires.size,inner.links.length);
  const a={x:21,y:-308,s:.77},b={x:87,y:-203,s:1.24};
  for(const u of [.02,.2,.36,.51,.67,.77,.9,.96,1]) {
    const r=normalized(a,b,u);
    const visible=[];
    for (const item of map.items.values()) {
      assert.ok(item.after>=0 && item.after<1,item.n.id);
      if(r<=item.after) continue;
      const p=place(item,a,b,u);
      for(const [other,q] of visible) {
        const dx=Math.abs(p.x-q.x)-(item.n.width*p.sx+other.n.width*q.sx)/2;
        const dy=Math.abs(p.y-q.y)-(item.n.height*p.sy+other.n.height*q.sy)/2;
        const pair=item.n.id+'/'+other.n.id;
        if(dx< -tolerance && dy< -tolerance) assert.fail('overlap '+pair);
        if(!item.n.origin && !other.n.origin &&
           (p.y-q.y)*(centre(item.n)-centre(other.n))< -tolerance) assert.fail('clock inversion '+pair);
      }
      visible.push([item,p]);
    }
    for(const wire of map.wires.values()) {
      if(r<=wire.a.after || r<=wire.b.after) continue;
      if(wire.a.n.y+wire.a.n.height>=wire.b.n.y) continue;
      const p=place(wire.a,a,b,u),q=place(wire.b,a,b,u);
      assert.ok(p.y+p.sy*wire.a.n.height/2<=q.y-q.sy*wire.b.n.height/2+tolerance,wire.key);
    }
  }
}

test('visible bubbles have no collisions or inverted reads during all four transitions',()=>{
  for(const model of ['h3','wan']) {
    for(const [step,layer,id,variant] of [[0,0,'q','normal'],[2,20,'prob'],[2,20,'q',model==='h3'?'fused':'normal'],
      model==='wan'?[3,39,'crossprob','fa2']:[48,49,'lang49']]) {
      const t=executionTree(model,step,layer);
      const {views,chain}=projections(t,id,step===2,variant);
      for(let i=0;i<4;i++) checkOrder(t,views[i],views[i+1],chain[i],chain[i+1]);
      const group=t.records.get(id).parents[0];
      if(group) {
        const folded=projectExecution(t,new Set(),group);
        drawFigure(t,folded,{});
        checkOrder(t,folded,views[3],folded.nodes.get(group),chain[3]);
      }
    }
  }
});

test('the H3 projection fans out along the original reads and keeps local reads inside their host',()=>{
  const tree=executionTree('h3',2,20),{views}=projections(tree,'q',false,'fused');
  const [stack,wide,math,ops,source]=views;
  const m=correspondence(tree,math,ops);
  assert.deepEqual(m.trunks.get('m-norm/m-qkv').sort(),['conditioned/k','conditioned/q']);
  assert.deepEqual(m.trunks.get('m-qkv/m-qkNorm').sort(),['kheads/knorm','qheads/qnorm']);
  assert.equal(m.wires.get('q/qheads').internal,true);
  assert.equal(m.wires.get('q/qheads').trunk,undefined);
  for(const [key,branches] of m.trunks) {
    const parent=math.links.find(e=>e.from+'/'+e.to===key);
    for(const k of branches) {
      const fine=ops.links.find(e=>e.from+'/'+e.to===k);
      assert.ok(fine.reads.some(([a,b])=>parent.reads.some(([u,v])=>a===u&&b===v)));
    }
  }
  const top=correspondence(tree,stack,wide);
  for (const key of top.trunks.keys()) assert.ok(stack.links.some(e=>e.from+'/'+e.to===key));
  const fused=correspondence(tree,ops,source,{parent:ops.nodes.get('k'),child:source.locate(tree.records.get('k'))});
  const split=source.rows.find(row=>row[0].tick===2);
  assert.equal(split.length,3);
  const a={x:0,y:0,s:.9},b={x:-193,y:30,s:1.2};
  for(const u of [0,.25,.5,.75,1]) {
    const y=split.map(n=>place(fused.items.get(n.id),a,b,u).y);
    close(y[0],y[1]); close(y[1],y[2]);
  }
});

test('the same point follows a shared rail and child pins meet both ends of the moving curve',()=>{
  const first=pathSlots('M20 4V8q0 3 3 3H67q3 0 3 3V177q0 3 3 3H77q3 0 3 3V187');
  const second=pathSlots('M40 20V25q0 4 4 4H84q4 0 4 4V205q0 4 4 4H94q4 0 4 4V223');
  const at=nearest(first,70,86);
  assert.equal(at.slot,4);
  const origin=along(first,at),target=along(second,at);
  close(origin.y,86);close(target.x,88);
  const a={x:307-origin.x*.9,y:115-origin.y*.9,s:.9};
  const b={x:307-target.x*1.7,y:115-target.y*1.7,s:1.7};
  const send={x:30,y:0,sx:.5,sy:.5,n:{x:40,y:0,height:12}};
  const receive={x:85,y:195,sx:.5,sy:.5,n:{x:98,y:230,height:14}};
  const start=startPath({a:send,b:receive},second,first);
  for(let k=0;k<=20;k++) {
    const u=k/20;
    const d=drawPath(start,second,a,b,u);
    const ends=d.match(/^M([-.\d]+) ([-.\d]+)/);
    const p=place(send,a,b,u);
    assert.ok(Math.abs(+ends[1]-p.x)<.01 && Math.abs(+ends[2]-p.y-14*p.sy)<.01);
    const rail=[...d.matchAll(/V([-.\d]+)/g)].some(([,y])=>Math.abs(+y-((a.y+177*a.s)*(1-u)+(b.y+205*b.s)*u))<.01);
    assert.ok(rail,d);
  }
  const journey=pathSlots('M30 40v7H69V400H80m4 -3-4 3 4 3',163,[69,47,400]);
  close(along(journey,nearest(journey,232,210)).x,232);
});

test('a miniature and its first moving frame use the same sibling positions and pin sizes',()=>{
  const t=executionTree('h3',2,20);
  const {views:[,,math,ops]}=projections(t,'q',false,'normal');
  const original=correspondence(t,math,ops),cell=original.items.get('k');
  const {parent,n:child}=cell,fx=.164,fy=-.198;
  const x=cell.x+fx*child.width*cell.sx,y=cell.y+fy*child.height*cell.sy;
  const px=(x-parent.x)/parent.width,py=(y-centre(parent))/parent.height;
  const moving=correspondence(t,math,ops,{parent,child,fx,fy,px,py});
  for(const n of cell.group.children) {
    const a=original.items.get(n.id),b=moving.items.get(n.id);
    for(const key of ['x','y','sx','sy']) close(a[key],b[key]);
  }
});

test('an emerging diagonal settles into a single rail clear of the clock and keeps both contacts',()=>{
  const to=pathSlots('M311 21V28q0 2 -2 2H96q-2 0 -2 2V190q0 2 2 2H198q2 0 2 2V203');
  const a={n:{x:311,y:0,height:14},x:312,y:7,sx:1,sy:1};
  const b={n:{x:200,y:210,height:18},x:136,y:219,sx:1,sy:1};
  const pose={x:0,y:0,s:1},from=startPath({a,b},to);
  const wire={a,b,from,to,channel:{left:[],right:[]}};
  for(const u of [.1,.3,.57,.83,1]) {
    const motion=shiftRail(wire,pose,pose,u,91);
    const {head,tail,base}=motion;
    const x=base[4][0]*(1-u)+to[4][0]*u+head;
    const y=base[4][6]*(1-u)+to[4][6]*u+tail;
    close(x,y);
    assert.ok(x>=91);
    const d=drawPath(from,to,pose,pose,u,motion);
    assert.ok(d.startsWith('M'+(312-u)+' 21'));
    assert.ok(d.endsWith('V203'));
  }
  const line=pathSlots('M311 21V27C311 93 200 93 200 192V203');
  const source=startPath({a,b},line,pathSlots('M260 21V27C260 93 260 93 260 192V203'));
  assert.ok(source.direct);
  assert.equal(drawPath(source,line,pose,pose,.5,releasePin(source,pose,.5)),
    'M311.5 21V27C311.5 93 168 93 168 192V203');
});

test('a carry rail turns locally around staggered children and straightens again on either bank',()=>{
  // The continuity SVG translates its columns by 40. Rails and node
  // centres must use the same coordinates before comparing clearances.
  const to=pathSlots('M80 20H120V204H80',40,[120,20,204]);
  const a={n:{x:110,y:10,height:20},x:110,y:20,sx:1,sy:1};
  const b={n:{x:110,y:194,height:20},x:110,y:204,sx:1,sy:1};
  const box=(x,y)=>({n:{x,y,width:20,height:22},pos:{x,y:y+11,sx:1,sy:1}});
  const upper=box(130,40),lower=box(190,130);
  const pose={x:0,y:0,s:1},from=startPath({a,b},to,to);
  const wire={a,b,from,to,trunk:'saved/input',channel:channel([upper,lower],'120 20 204',40)};
  const route=u=>shiftRail(wire,pose,pose,u,90);
  const paint=u=>drawPath(from,to,pose,pose,u,route(u));
  const straight='M120 20H160V204H120';
  assert.equal(paint(0),straight);
  upper.pos.x=168;
  lower.pos.x=153;
  const mid=route(.5);
  assert.ok(mid.bends.some(p=>p.y===40 && p.x>178));
  assert.ok(mid.bends.some(p=>p.y===152 && p.x<143));
  assert.ok(mid.bends.every((p,i,points)=>!i || p.y>=points[i-1].y));
  assert.match(paint(.5),/^M120 20H.*C.*H120$/);
  // Reversing the gesture reuses the same branch, not the previous bends.
  upper.pos.x=130;
  lower.pos.x=190;
  assert.equal(route(1).bends,undefined);
  assert.equal(paint(1),straight);
});

test('the three projection reads separate vertically from inside their own operation, including corner anchors',()=>{
  const t=executionTree('h3',2,20);
  for(const small of [false,true]) for(const id of ['q','k','v']) {
    const {views:[,,,ops,code],chain:[,,,parent,child]}=projections(t,id,small,'normal');
    for(const fx of [-.499,0,.499]) for(const fy of [-.499,0,.499]) {
      const map=correspondence(t,ops,code,{parent,child,fx,fy});
      const here=map.items.get(child.id);
      close(here.x+fx*child.width*here.sx,parent.x+fx*parent.width);
      close(here.y+fy*child.height*here.sy,centre(parent)+fy*parent.height);
      let bottom=-Infinity;
      for(const key of ['i0','i1','i2','i3','i4','i5']) {
        const {box,parent:p}=map.items.get(key);
        assert.ok(box[2]>=p.y-tolerance && box[3]<=p.y+p.height+tolerance);
        assert.ok(box[2]>bottom,key+' must clear the preceding call');
        bottom=box[3];
      }
      assert.deepEqual(['i0','i1','i2'].map(k=>map.wires.get('input0/'+k).trunk),
        ['conditioned/q','conditioned/k','conditioned/v']);
    }
  }
});

test('the execution lifetime is identical across projections, while site-private values remain local',()=>{
  for(const model of ['h3','wan']) {
    const t=executionTree(model,2,20);
    const {views:[stack,wide,math,ops,code]}=projections(t,'q',false,'normal');
    const op=t.records.get('q'),life=valueLife(t,op);
    for(const view of [stack,wide,math,ops,code]) {
      const band=lifeBand(t,view,view===code?view.locate(op):op,op);
      assert.ok(band.includes('data-birth-at="'+life.birth.index+'"'));
      assert.ok(band.includes('data-last-at="'+life.last.index+'"'));
    }
    const local=[...code.nodes.values()].find(n=>!n.results && !n.origin);
    assert.ok(lifeBand(t,code,local,op).includes('data-birth-at=""'));
  }
});

test('compressed lifetime markers never run backwards through a layer, call or ruler boundary',()=>{
  for(const model of ['wan','h3']) {
    for(const [step,layer] of [[0,0],[2,20],model==='h3'?[48,49]:[3,39]]) {
      const t=executionTree(model,step,layer);
      const stack=stackMap(t),wide=continuityWindow(t);
      for(const view of [stack,wide]) {
        let last=-Infinity;
        for(let i=0;i<t.clock.total;i++) {
          const {y}=view.life.locate(t.clock.at(i));
          if(!(y>=last)) assert.fail([model,step,layer,view.kind,i,last,y].join(' '));
          last=y;
        }
        for(const n of t.leaves) {
          if(n.jump) continue;
          const span=lifeBand(t,view,n,n);
          const y=+span.match(/data-birth-y="([^"]+)"/)[1];
          const end=+span.match(/data-last-y="([^"]+)"/)[1];
          assert.ok(y<=end,n.id);
          for(const [,cy] of span.matchAll(/data-use-at="[^"]+" cx="[^"]+" cy="([^"]+)"/g)) {
            assert.ok(+cy>=y && +cy<=end,n.id);
          }
        }
      }
    }
  }
});
