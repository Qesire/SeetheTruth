// Imported by research-atlas.test.js, including the dependency-free CI job.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { executionTree, projectExecution, paths } from '../src/lib/atlas-execution.js';
import { projectMathematics, mathAt } from '../src/lib/atlas-projection.js';
import { structures, essays, essayURL, layerWeights, mathRequest, overviewAlpha } from '../src/lib/atlas-math.js';
import { handoffs, timeSpans } from '../src/lib/atlas-time.js';
import { trailFor } from '../src/lib/atlas-trails.js';
import { drawFigure } from '../src/lib/atlas-figure.js';
import { closureAtlas, compareClosures, comparisonInk } from '../src/lib/atlas-closures.js';
import { boundaryLoops, enclosure, roundLoop } from '../src/lib/atlas-contours.js';
import { continuityWindow } from '../src/lib/atlas-continuity.js';
import { drawSpace } from '../src/lib/atlas-space.js';
import { steps } from '../src/lib/wan-information-flow.js';
import { clocks } from '../src/lib/h3-behavior.js';
import { inputPoints, valueLife } from '../src/lib/atlas-values.js';

const models = Object.keys(paths);
const contexts = model => [[0,0],[2,20],[paths[model].calls-1,paths[model].layers-1]];
const count = { wan:6716, h3:74723 };
const edgeKey = ([from,to]) => from+'/'+to;
const pairs = tree => tree.leaves.flatMap(op => op.reads.map(id=>[id,op.id]));

function verifyProjection(tree, view) {
  assert.equal(view.owner.size,tree.leaves.length);
  const external = new Set();
  for (const leaf of tree.leaves) {
    const target = view.owner.get(leaf.id);
    assert.ok(view.nodes.get(target).members.includes(leaf.id));
    for (const source of leaf.reads) {
      assert.ok(tree.records.get(source).last < leaf.first);
      if (view.owner.get(source) !== target) external.add(source+'/'+leaf.id);
    }
  }
  for (const { from,to,reads } of view.links) {
    assert.ok(reads.length);
    const a = view.nodes.get(from), b = view.nodes.get(to);
    assert.ok(a.rank < b.rank && a.last < b.first && a.tick < b.tick);
    for (const [u,v] of reads) {
      assert.equal(view.owner.get(u),from);
      assert.equal(view.owner.get(v),to);
      assert.ok(external.delete(u+'/'+v));
    }
  }
  assert.equal(external.size,0);
  assert.equal([...view.nodes.values()].reduce((acc,n)=>acc+n.members.length,0),tree.leaves.length);
}

test('the clock is reversible and every call/layer unfolds the same order with no skipped or duplicated step', () => {
  let instances = 0;
  for (const model of models) {
    const { calls,layers } = paths[model];
    const reference = executionTree(model).clock;
    assert.equal(reference.total,count[model]);
    assert.equal(reference.layerTicks, model==='wan' ? 32 : 22);
    assert.equal(reference.tickCount, model==='wan' ? 5274 : 54973);
    for (const invalid of [-1,.5,reference.tickCount]) assert.equal(reference.atTick(invalid),null);
    for (let tick=0; tick<reference.tickCount; tick++) {
      const first=reference.atTick(tick);
      assert.equal(reference.tickAt(first.index),tick);
      assert.equal(reference.tickAt(first.index-1),tick-1);
    }
    for (const invalid of [-1,.5,reference.total]) assert.equal(reference.at(invalid),null);
    for (let i=0; i<reference.total; i++) {
      const p = reference.at(i);
      assert.equal(reference.indexOf(p.id,p.step,p.layer),i);
    }
    for (let step=0; step<calls; step++) for (let layer=0; layer<layers; layer++) {
      const tree = executionTree(model,step,layer);
      instances++;
      assert.deepEqual(tree.clock.lists,reference.lists);
      assert.deepEqual(tree.clock.ticks,reference.ticks);
      assert.deepEqual(timeSpans(tree,tree.leaves.map(n=>n.id)),[[0,reference.total-1]]);
      const math = projectMathematics(tree);
      verifyProjection(tree,math);
      const folded = projectExecution(tree,new Set(['head',layer%2 ? 'attention' : 'write',step%2 ? 'entry' : 'encode']));
      verifyProjection(tree,folded);
      const [next] = handoffs(tree,'afterFFN');
      assert.equal(next.id,layer===layers-1?'final':'residual');
      assert.equal(next.layer,Math.min(layer+1,layers-1));
      assert.equal(next.step,step);
      const video = handoffs(tree,'nextV')[0];
      assert.equal(video.id,step===calls-1 ? model==='wan'?'decode0':'unpack' : model==='wan'?'concat':'video');
      assert.equal(video.step,Math.min(step+1,calls-1));
      if (model==='h3') {
        const audio = handoffs(tree,'nextA')[0];
        assert.equal(audio.id,step===calls-1?'mono':'audio');
        assert.equal(audio.step,video.step);
        assert.equal(audio.layer,video.layer);
        assert.ok(tree.clock.indexOf('finalText') < tree.clock.indexOf('condition'));
      }
    }
  }
  assert.equal(instances,2610);
});

test('every folded module reserves enough width for its ports even when its neighbours expand',()=>{
  for(const model of models) for(const [k,l] of contexts(model)) {
    const t=executionTree(model,k,l);
    const groups=[...t.records.values()].filter(n=>n.group);
    for(const g of groups) {
      for(const expanded of [[g.id,...g.parents],groups.filter(n=>n!==g).map(n=>n.id)]) {
        const view=projectExecution(t,new Set(expanded));
        const svg=drawFigure(t,view,{small:true});
        assert.doesNotMatch(svg,/NaN|undefined|Infinity/);
        const width=Number(/viewBox="0 0 (\d+) /.exec(svg)[1]);
        for (const n of view.nodes.values()) {
          assert.ok(n.x-n.width/2>=92 && n.x+n.width/2<=width);
        }
      }
    }
  }
});

test('vertical distance encodes logical time, including parallel branches, unfolded stages and three-layer writebacks', () => {
  const centre = n => n.y+n.height/2;
  for (const model of models) for (const [k,l] of contexts(model)) {
    const tree=executionTree(model,k,l), {clock}=tree;
    for (const small of [true,false]) {
      const raw=projectExecution(tree,new Set(tree.records.keys()));
      for (const view of [raw,projectExecution(tree),projectExecution(tree,new Set(tree.records.keys()),'q'),projectMathematics(tree)]) {
        const svg=drawFigure(tree,view,{small});
        const {unit,breaks}=view.scale;
        let last,bottom;
        for (const row of view.rows) {
          const n=row[0];
          const baseline=o=>centre(o)-unit*o.offset;
          assert.ok(row.every(o=>o.tick===n.tick && baseline(o)===baseline(n) && o.tick===clock.tickAt(o.last)));
          assert.equal(unit,n.height+24);
          if (last) {
            const dt=n.tick-last.tick;
            assert.ok(dt>=1);
            // The last sibling and first successor bound a single clear
            // channel. A hidden interval must have an explicit scale break.
            assert.equal(Math.min(...row.map(o=>o.y))-bottom,24);
            const cut=breaks.find(g=>g.from===last.tick && g.to===n.tick);
            assert.equal(!!cut,dt>1);
            if (cut) assert.equal(cut.y,bottom+12);
          }
          bottom=Math.max(...row.map(o=>o.y+o.height));
          last=n;
        }
        assert.equal((svg.match(/data-time-break=/g)||[]).length,breaks.length);
      }
      const pos=id=>centre(raw.nodes.get(id));
      const delta=(a,b)=>pos(b)-pos(a);
      const order=model==='wan'
        ? ['patchConv','position','patchRows','validLength','patch','q','qnorm','qheads','k','knorm','kheads','v','vheads','qrope','krope','qPacked','kPacked','vPacked','scores']
        : ['video','audio','embed','q','k','v','qheads','kheads','vheads','qnorm','knorm','qrope','krope'];
      for (let i=1;i<order.length;i++) assert.ok(delta(order[i-1],order[i])>0);
      if (model==='h3') {
        assert.equal(delta('q','k'),raw.scale.unit/8);
        assert.equal(delta('up','glu'),0);
        assert.ok(delta('unpack','mono')>0 && delta('mono','videoIn')>0 && delta('rgb','audioIn')>0);
      }
      const dy=(a,b)=>{
        const rows=raw.rows.slice(raw.nodes.get(a).rank,raw.nodes.get(b).rank+1);
        let steps=0;
        for(let i=1;i<rows.length;i++)
          steps+=1+Math.max(...rows[i-1].map(n=>n.offset))-Math.min(...rows[i].map(n=>n.offset));
        return (steps+tree.records.get(b).offset-tree.records.get(a).offset)*raw.scale.unit;
      };
      assert.equal(delta('vheads','context'),dy('vheads','context'));
      assert.equal(delta('residual','afterFFN'),dy('residual','afterFFN'));
    }
    const wide=continuityWindow(tree);
    const rows=[...wide.nodes.values()].filter(n=>n.snapshotTick!=null);
    for (const n of rows) {
      assert.ok(n.tick<=n.snapshotTick);
      assert.equal(centre(n)-centre(rows[0]), (n.snapshotTick-rows[0].snapshotTick)*wide.scale.unit);
    }
    const first=wide.nodes.get('block'+wide.start+'-ffn-video');
    const last=wide.nodes.get('block'+wide.end+'-ffn-video');
    assert.equal(centre(last)-centre(first),2*clock.layerTicks*wide.scale.unit);
  }
});

test('every concrete read survives folding, with exact reader counts and no cross-channel state leak', () => {
  for (const model of models) {
    const tree = executionTree(model,2,20);
    // Flatten reads independently from the compressed reader intervals.
    const { clock } = tree;
    const consumers = new Map();
    const views = contexts(model).map(([k,l])=>{
      const t=executionTree(model,k,l);
      const folded = point => {
        if (!['request','decode'].includes(point.zone) && point.step!==k) return 'step'+point.step;
        if (point.zone==='block' && point.layer!==l) return 'layer'+point.layer;
        return point.id;
      };
      return { t, folded, reads:new Set() };
    });
    for (let i=0; i<clock.total; i++) {
      const p=clock.at(i);
      for (const from of inputPoints(tree,p)) {
        assert.ok(from.index < i);
        if (!consumers.has(from.index)) consumers.set(from.index,[]);
        consumers.get(from.index).push(i);
        for (const view of views) {
          const a=view.folded(from), b=view.folded(p);
          if (a!==b) view.reads.add(a+'/'+b);
        }
      }
    }
    for (const {t,reads} of views) assert.deepEqual(reads,new Set(pairs(t).map(edgeKey)));
    for (let i=0; i<clock.total; i++) {
      const p=clock.at(i);
      const reads=consumers.get(i) || [];
      const life=valueLife(tree,p);
      assert.equal(life.count,reads.length,p.id);
      assert.equal(life.first?.index,reads[0],p.id);
      assert.equal(life.last?.index,reads.at(-1),p.id);
      if (p.id==='nextA') assert.deepEqual(life.groups.map(g=>g.id),p.step===48?['mono']:['audio','nextA']);
      if (p.id==='nextV' && model==='h3') assert.deepEqual(life.groups.map(g=>g.id),p.step===48?['unpack']:['video','nextV']);
    }
    if (model==='wan') {
      const text=valueLife(tree,tree.records.get('text'));
      assert.equal(text.count,80);
      assert.equal(text.last.id,'crossv');
    } else {
      const condition=valueLife(tree,tree.records.get('condition'));
      assert.equal(condition.last.id,'embed');
      assert.equal(condition.last.step,48);
      // Layout reads text tags and the prepared extent, never the hidden state.
      assert.equal(condition.count,49);
      assert.deepEqual(tree.records.get('position').reads,['textTags','layout']);
      assert.equal(valueLife(tree,tree.records.get('textTags')).last.id,'position');
      assert.equal(valueLife(tree,tree.records.get('finalText')).count,0);
    }
  }
});

function checkPoints(tree, points) {
  let last = -1;
  for (const p of points) {
    assert.equal(tree.clock.indexOf(p.id,p.step,p.layer),p.index);
    assert.equal(tree.clock.at(p.index).id,p.id);
    assert.ok(p.index>last,p.id);
    last = p.index;
  }
}

test('each coloured boundary has a feature space, ordered lifetime and a complete, exact graph cut', () => {
  for (const model of models) for (const position of contexts(model)) {
    const tree = executionTree(model,...position);
    const defs = closureAtlas(tree);
    const units = tree.leaves.filter(n=>n.unit);
    assert.equal(units.length,model==='wan'?73:156);
    for (const op of units) {
      const item = defs.layerAt(op);
      assert.equal(item.parameter,op.path);
      assert.deepEqual([...item.members],[op.id]);
      assert.equal(item.unit.op,op.id);
    }
    const reads = pairs(tree);
    for (const item of defs.items.values()) {
      const c = defs.describe(item);
      assert.ok(c.points.length>=2 && c.geometry && c.life && c.formula);
      assert.doesNotMatch(drawSpace(tree,c)+JSON.stringify(c),/undefined|NaN|Infinity|<script/i);
      checkPoints(tree,c.points);
      for (const [name,a,b] of [['input',false,true],['inside',true,true],['output',true,false]]) {
        const expected = reads.filter(([u,v])=>c.members.has(u)===a && c.members.has(v)===b);
        assert.deepEqual(c[name].map(edgeKey),expected.map(edgeKey));
      }
      assert.deepEqual(c.spans,timeSpans(tree,[...c.members]));
    }
    const inside = (key,id) => defs.lookup(key).members.has(id);
    assert.ok(inside('main','residual') && inside('main','afterFFN') && !inside('main','vhead'));
    assert.ok(inside('attention','prob') && !inside('attention','norm2'));
    assert.ok(inside('video','nextV') && !inside('reference','nextV') && !inside('text','nextV'));
    if (model==='h3') {
      assert.deepEqual(defs.describe(defs.lookup('unit-lang49')).output.map(edgeKey),['lang49/lang50','lang49/condition']);
      assert.deepEqual(defs.describe(defs.lookup('unit-lang63')).output.map(edgeKey),['lang63/finalText']);
      assert.ok(inside('audio','nextA') && !inside('audio','nextV') && !inside('video','nextA'));
      assert.ok(inside('reference','targetV') && !inside('reference','unpack'));
      for (const role of defs.roles) assert.ok(role.members.has('context'));
    } else {
      assert.ok(inside('text','crossk') && !inside('video','crossk') && !inside('text','afterCross'));
      assert.ok(inside('reference','patch') && !inside('reference','residual'));
    }
  }
});

test('module intersections preserve nested inputs, the V skip, and both outgoing residual reads', () => {
  for(const model of models) {
    const tree=executionTree(model,0,20);
    const {lookup}=closureAtlas(tree);
    const a=lookup('attention'), q=lookup('qkv');
    const {joint,forward,reverse}=compareClosures(tree,a,q);
    assert.deepEqual(new Set(joint),q.members);
    assert.deepEqual(forward.map(edgeKey),['conditioned/q','conditioned/k','conditioned/v']);
    const wan=model==='wan';
    assert.deepEqual(reverse.map(edgeKey),wan?['qrope/qPacked','krope/kPacked','vheads/vPacked']:['qrope/scores','krope/scores','vheads/context']);
    const boundary=compareClosures(tree,wan?lookup('cross'):a,lookup('ffn'));
    assert.deepEqual(boundary.joint,[]);
    assert.deepEqual(boundary.reverse,[]);
    assert.deepEqual(boundary.forward,[['norm2'],['afterFFN']].map(([id])=>[wan?'afterCross':'afterSelf',id]));
    assert.deepEqual(compareClosures(tree,q,a).forward,reverse);
  }
});

test('the three-layer view hands off targets, re-reads stored conditions and stops at each decoder', () => {
  for (const model of models) for (const position of contexts(model)) {
    const t = executionTree(model,...position);
    const view = continuityWindow(t);
    const defs = closureAtlas(t);
    const last = t.step===t.spec.calls-1;
    assert.equal(view.end-view.start,2);
    assert.ok(view.start<=t.layer && view.end>=t.layer);
    for (const n of view.nodes.values()) {
      assert.equal(t.clock.indexOf(n.op,n.step,n.layer),n.index);
      assert.ok(defs.lookup(n.field));
    }
    for (const op of t.records.values()) assert.ok(view.locate(op));
    for (let l=view.start;l<=view.end;l++) {
      const at = (part) => view.nodes.get('block'+l+part);
      assert.equal(at('-layer').op,'residual');
      assert.equal(at('-attention-module').op,'prob');
      assert.ok(at('-layer').index<at('-attention-video').index);
      assert.ok(at('-attention-video').index<at('-ffn-video').index);
      if (l<view.end) assert.equal(at('-ffn-video').index+1,view.nodes.get('block'+(l+1)+'-layer').index);
      if (l!==t.layer) assert.equal(view.locate(t.records.get('layer'+l)).layer,l);
    }
    const at = key => view.nodes.get(key);
    const centre=id=>at(id).y+at(id).height/2;
    const main=[...view.nodes.values()].filter(n=>n.row.startsWith('block'));
    for(const n of main) {
      assert.equal(centre(n.id)-centre(main[0].id),(n.at-main[0].at)*view.scale.unit);
    }
    for (const band of view.scale.sections) {
      const members=[...view.nodes.values()].filter(n=>n.index>=band.lo&&n.index<=band.hi&&n.row!=='origin');
      assert.ok(members.length);
      for (const n of members) assert.equal(centre(n.id),band.baseline+(n.index-band.lo)*band.unit);
    }
    if (model==='h3') {
      assert.equal(centre('input-video'),centre('input-reference'));
      for(const [a,b] of [['input-video','input-audio'],['input-audio','input-text'],['input-text','entry-module'],
        ['head-video','head-audio'],['head-audio','head-reference'],['update-video','update-audio'],['continue-video','continue-audio']])
        assert.ok(centre(a)<centre(b),a+' → '+b);
    } else {
      assert.ok(centre('input-video')<centre('input-text'));
      assert.ok(centre('block'+view.start+'-cross-text')<centre('block'+view.start+'-cross-video'));
    }
    assert.equal(at('continue-video').op,handoffs(t,'nextV')[0].id);
    assert.equal(at('continue-video').step,handoffs(t,'nextV')[0].step);
    if (model==='h3') assert.equal(at('continue-audio').op,handoffs(t,'nextA')[0].id);
    assert.equal((view.svg.match(/data-reuse=/g)||[]).length,last?0:2);
    assert.equal((view.svg.match(/data-carry=/g)||[]).length,model==='wan'?1:2);
    for (const r of ['text','reference']) {
      const stop = at('continue-'+r);
      if (last) assert.equal(stop,undefined);
      else {
        const source = at('origin-'+r).op;
        assert.equal(stop.step,t.step+1);
        assert.ok(t.records.get(stop.op).reads.includes(source));
      }
    }
  }
});

// Independent even-odd point-in-polygon oracle. Test the actual SVG layout,
// including non-convex gaps and folded nodes with only partial membership.
function contains(loops,x,y) {
  let inside=false;
  for (const loop of loops) for (const [i,[a,b]] of loop.entries()) {
    const [c,d]=loop.at(i-1);
    if ((b>y)!==(d>y) && x<a+(c-a)*(y-b)/(d-b)) inside=!inside;
  }
  return inside;
}
test('closed contours keep holes and disconnected pieces, never swallow unrelated node centres', () => {
  const rect=(x,y,right,bottom)=>({x,y,right,bottom});
  const loops=boundaryLoops([rect(0,0,4,1),rect(0,1,1,4),rect(3,1,4,4),rect(1,3,3,4),rect(4,4,5,5)]);
  assert.equal(loops.length,3);
  assert.equal(contains(loops,2,2),false);
  assert.ok(contains(loops,.5,2) && contains(loops,4.5,4.5));
  for (const loop of loops) assert.match(roundLoop(loop),/^M[^Z]+Z$/);
  for (const model of models) for (const small of [false,true]) {
    const t = executionTree(model,2,20);
    const defs=closureAtlas(t);
    const views=[projectExecution(t),projectExecution(t,new Set(t.records.keys())),projectMathematics(t)];
    for (const view of views) {
      drawFigure(t,view,{small});
      for (const c of [...defs.items.values(), ...defs.modules.map(c=>({...c,...comparisonInk}))]) {
        const shape=enclosure(view,c);
        assert.ok(shape.loops.length>0,c.key);
        for (const n of view.nodes.values()) {
          const included=n.members.filter(id=>c.members.has(id));
          const partial=included.length>0 && (included.length!==n.members.length || included.some(id=>c.partialRanges.includes(id)));
          assert.equal(contains(shape.loops,n.x,n.y+n.height/2),included.length>0,c.key+'/'+n.id);
          assert.equal(shape.partial.includes(n.id),partial);
        }
      }
    }
  }
});

test('each article lands on the correct operation in both models, with increasing timestamps on all guided paths', () => {
  assert.equal(essays.length,12);
  assert.equal(new Set(essays.map(n=>n.slug)).size,essays.length);
  assert.equal(mathRequest('?model=wan&math=missing'),null);
  assert.equal(mathRequest('?model=none&math=mass'),null);
  for (const n of essays) {
    const body=readFileSync(new URL('../src/notes/'+n.slug+'.mdx',import.meta.url),'utf8');
    assert.match(body,/\$\$/);
    assert.match(body,/\/blob\/[0-9a-f]{40}\/[^)]+#L\d+-L\d+/);
    for (const model of models) {
      const arg=mathRequest(essayURL('',n,model));
      const t=executionTree(model,arg.step,arg.layer);
      assert.equal(mathAt(projectMathematics(t),t.records.get(arg.op)).family,arg.math);
      if (n.field) assert.ok(closureAtlas(t).lookup(arg.field)?.members.has(arg.op));
    }
  }
  let count=0;
  for (const model of models) for (const position of contexts(model)) {
    const t=executionTree(model,...position);
    const math=projectMathematics(t);
    assert.equal(new Set([...math.nodes.values()].map(n=>n.family)).size,structures.length);
    for (const item of structures) {
      const points=trailFor(t,item.id);
      checkPoints(t,points);
      count+=points.length;
    }
  }
  assert.equal(count,3*89);
});

test('overlay weights form a monotone, history-free transition with a single readable layer', () => {
  let lastOps=0,lastWide=1;
  for (let i=36; i<=200; i++) {
    const z=i/100;
    const {math,ops,continuity,source,level,contours}=layerWeights(z);
    assert.ok(Math.abs(math+ops+continuity+source-1)<1e-12);
    assert.ok([math,ops,continuity,source,contours].every(w=>w>=0 && w<=1));
    assert.ok(ops+source>=lastOps && continuity<=lastWide);
    assert.ok({math,ops,continuity,source}[level]>=.5-1e-12);
    lastOps=ops+source;
    lastWide=continuity;
  }
  assert.equal(overviewAlpha(.5,.5),1);
  assert.equal(overviewAlpha(1,.5),0);
  assert.equal(steps[1].sigma,15/16);
  const mid=clocks(1,3);
  assert.ok(Math.abs(mid.video-1/13)<1e-12 && Math.abs(mid.audio-1/4)<1e-12);
});
