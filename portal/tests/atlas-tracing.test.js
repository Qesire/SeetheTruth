import test from 'node:test';
import assert from 'node:assert/strict';
import { executionTree, projectExecution } from '../src/lib/atlas-execution.js';
import { projectMathematics } from '../src/lib/atlas-projection.js';
import { instructions } from '../src/lib/atlas-instructions.js';
import { drawMicro } from '../src/lib/atlas-micro-figure.js';
import { drawFigure } from '../src/lib/atlas-figure.js';
import { continuityWindow } from '../src/lib/atlas-continuity.js';
import { timingTemplate, readTiming, timeText, intervalUnion, sameTiming, projectTiming } from '../src/lib/atlas-durations.js';
import { projectionSample } from '../src/lib/atlas-timing-control.js';
import { drawTimeScale } from '../src/lib/atlas-time-scale.js';
import samples from '../src/data/atlas-projection-timings.json' with {type:'json'};

const checked=(data,tree,view)=>readTiming(data,tree,view,{example:true});
const center=n=>n.y+n.height/2;
const sections=(svg,attr)=>[...svg.matchAll(new RegExp(attr+'="([^"]+)"','g'))].map(m=>m[1]);
const same=(a,b)=>assert.ok(Math.abs(a-b)<1e-6,a+' vs '+b);

test('each wire resolves to two real buttons in every projection and exports without a hit surface',()=>{
  for(const model of ['wan','h3']) for (const [step,layer] of [[0,0],[2,20]]) {
    const tree=executionTree(model,step,layer);
    for(const v of [projectExecution(tree,new Set(['attention'])),projectMathematics(tree),instructions(tree,'q')]) {
      const draw=v.kind==='source'?drawMicro:drawFigure;
      const svg=draw(tree,v);
      const keys=v.links.map(l=>l.from+'/'+l.to);
      assert.deepEqual(sections(svg,'data-wire'),keys);
      assert.deepEqual(sections(svg,'data-read'),keys);
      assert.equal(svg.match(/data-wire-hit=/g).length,keys.length);
      for(const key of keys) for(const id of key.split('/')) assert.ok(v.nodes.has(id),key);
      const exported=draw(tree,v,{interactive:false});
      assert.ok(!exported.includes('data-wire-hit'));
      assert.deepEqual(sections(exported,'data-wire'),keys);
      for (const url of sections(exported,'marker-end')) assert.ok(exported.includes('id="'+url.slice(5,-1)+'"'));
    }
    const v=continuityWindow(tree);
    const keys=sections(v.svg,'data-wire');
    assert.ok(keys.includes('origin-text/continue-text'));
    assert.ok(keys.includes('origin-video/update-video'));
    assert.match(v.svg,/data-carry="video" data-rail="[^"]+"[^>]*>[\s\S]*?data-direction=/);
    if(model==='wan') {
      const reads=[...v.svg.matchAll(/<g data-wire="input-text\/[^"]+"[^>]*>(.*?)<\/g>/g)];
      assert.equal(reads.filter(m=>m[1].includes('data-direction=')).length,1);
    }
    assert.equal(new Set(keys).size,keys.length);
    for (const key of keys) for (const id of key.split('/')) assert.ok(v.nodes.has(id),key);
  }
});

test('fused slices keep their own shaft identities and active rails stay within the page',()=>{
  const tree=executionTree('h3',1,2,{fused:true});
  const v=instructions(tree,'q','fused');
  const svg=drawMicro(tree,v);
  for(const [i,x] of ['q','k','v'].entries()) assert.ok(svg.includes('data-wire="i0/i'+(i+1)+'" data-signal="'+x+'"'));
  for(const [i,x] of ['q','k','v'].entries()) assert.ok(svg.includes('data-wire="i'+(i+1)+'/i'+(i+4)+'" data-signal="'+x+'"'));
  for(const mark of svg.matchAll(/data-direction="" d="([^"]+)"/g)) assert.doesNotMatch(mark[1],/[LHV]/);
  for(const p of sections(svg,'data-rail')) {
    const [x,a,b]=p.split(' ').map(Number);
    assert.ok(x>92&&x<896&&a<b);
  }
});

test('one real median repetition per device and branch, with exact source correspondence',()=>{
  assert.equal(samples.length,6);
  assert.equal(new Set(samples.map(({atlas:m})=>[m.model,m.variant,m.clock].join('/'))).size,6);
  for(const data of samples) {
    const m=data.atlas, tree=executionTree(m.model,2,20,{fused:m.variant==='fused'});
    const v=instructions(tree,'q',m.variant), record=checked(data,tree,v);
    assert.deepEqual(record,projectionSample(tree,m.clock));
    assert.ok(record.fixture.device && record.fixture.torch);
    assert.equal(record.events.length,v.rows.filter(r=>!r[0].origin).length);
    assert.equal(record.byStep.size,[...v.nodes.values()].filter(n=>!n.origin).length);
    assert.equal(record.byOp.size,10);
    same(record.total,m.elapsedUs[m.chosen-1]);
    same(record.total,m.elapsedUs.toSorted((a,b)=>a-b)[2]);
    assert.ok(!sameTiming(record,executionTree(m.model,2,21,{fused:tree.fused})));
    const op=projectExecution(tree,new Set(['attention']));
    const math=projectMathematics(tree);
    for(const graph of [op,math]) {
      const svg=drawFigure(tree,graph,{timing:record,interactive:false,selected:'q'});
      assert.ok(graph.intervals.size>=4);
      assert.ok(!graph.intervals.has('norm'));
      assert.match(svg,/data-time-strip=/);
      assert.doesNotMatch(svg,/NaN|undefined/);
    }
    if(tree.fused) {
      assert.deepEqual(record.byStep.get('i1'),record.byStep.get('i3'));
      for (const id of ['k','v']) {
        assert.deepEqual(record.byOp.get(id),record.byOp.get('q'));
        same(op.nodes.get(id).y,op.nodes.get('q').y);
      }
    } else if(m.model==='h3') {
      assert.ok(op.nodes.get('q').y<op.nodes.get('k').y);
      assert.ok(op.nodes.get('k').y<op.nodes.get('v').y);
    }
    assert.equal(projectTiming(record,instructions(tree,'up')).size,0);
    const basic=drawMicro(tree,v);
    const timed=drawMicro(tree,v,{timing:record,interactive:false,selected:'i0'});
    assert.ok(Number(/height="(\d+)"/.exec(timed)[1])<Number(/height="(\d+)"/.exec(basic)[1]));
    assert.doesNotMatch(timed,/NaN|undefined/);
    assert.match(timed,/data-time-strip=/);
    let prev, latest=0;
    for(const row of v.rows.filter(row=>!row[0].origin)) {
      const n=row[0], t=record.byStep.get(n.id);
      const end=Math.max(latest,t.end);
      if(prev) {
        same(center(n)-center(prev),98+24*(end-latest)/record.total);
        assert.ok(n.y>=prev.y+prev.height+24-1e-7);
      }
      latest=end;
      prev=n;
    }
    const full=drawTimeScale(record);
    const longest=record.events.reduce((best,e)=>e.end-e.start>best.end-best.start?e:best);
    const cropped=drawTimeScale(record,{focus:record.byStep.get(longest.ids[0]),lens:true});
    const a=Number(sections(cropped,'data-low')[0]), b=Number(sections(cropped,'data-high')[0]);
    assert.ok(a<=longest.start && b>=longest.end && b-a<record.total);
    const zoom=drawTimeScale(record,{focus:record.byStep.get('i4'),lens:true});
    assert.ok(Number(sections(zoom,'data-high')[0])-Number(sections(zoom,'data-low')[0])<record.total);
    assert.equal(sections(full,'data-time-event').length,record.events.length);
  }
});

test('only a compatible event trace is accepted, aggregated costs and changed source bindings are rejected',()=>{
  const tree=executionTree('h3',2,20), v=instructions(tree,'q');
  const bad=[
    m=>m.atlas.model='wan',m=>m.atlas.variant='fused',m=>m.atlas.step=8,m=>m.atlas.clock='unknown',
    m=>m.atlas.sources.hm='wrong',m=>m.traceEvents.pop(),m=>m.traceEvents.push(m.traceEvents[2]),
    m=>m.traceEvents[0].ph='B',m=>m.traceEvents[1].ts=NaN,m=>m.traceEvents[2].pid=3,
    m=>m.traceEvents[1].dur=-2,m=>m.traceEvents[1].ts=0,m=>m.traceEvents[1].dur=Infinity,
    m=>{m.traceEvents[3].tid=2;m.traceEvents[3].ts=1;},
  ];
  const raw=samples.find(s=>s.atlas.model==='h3'&&s.atlas.variant==='normal');
  for(const change of bad) {
    const m=structuredClone(raw);
    change(m);
    assert.throws(()=>checked(m,tree,v));
  }
  assert.throws(()=>readTiming(raw,tree,v));
  assert.throws(()=>readTiming({host_wall_ms:900},tree,v));
  assert.throws(()=>readTiming(timingTemplate(tree,v),tree,v));
  const valid=structuredClone(raw);
  valid.atlas.step=3; valid.atlas.layer=21;
  valid.traceEvents.reverse();
  valid.traceEvents.push({ph:'X',name:'profiler metadata'});
  const record=readTiming(valid,tree,v);
  assert.equal(record.example,false);
  assert.equal(record.byStep.size,30);
});

test('different lanes can overlap, idle gaps remain gaps and an interval union never double counts work',()=>{
  const tree=executionTree('h3',2,20), v=projectExecution(tree,new Set(['attention']));
  const data=timingTemplate(tree);
  data.traceEvents=data.traceEvents.filter(e=>/\/(q|k|v|qheads)$/.test(e.name));
  assert.equal(data.traceEvents.length,4);
  for(const e of data.traceEvents) {
    const id=e.name.split('/').at(-1);
    Object.assign(e,{ts:id==='qheads'?102000:1000,tid:id,dur:id==='v'?5:12});
  }
  const result=readTiming(data,tree);
  assert.equal(result.total,101012);
  const svg=drawFigure(tree,v,{timing:result});
  assert.doesNotMatch(svg,/NaN|undefined/);
  same(v.nodes.get('q').y,v.nodes.get('k').y);
  assert.ok(v.nodes.get('v').y<v.nodes.get('q').y);
  // Equal spans are different calls on different streams.
  for(const key of ['q','k','v']) {
    const focus=v.intervals.get(key);
    const strip=drawTimeScale(result,{focus});
    const marked=[...strip.matchAll(/<g data-time-event="(\d+)"[^>]* data-time-focus=/g)];
    assert.equal(marked.length,1);
    assert.deepEqual(result.events[Number(marked[0][1])].ops,[key]);
  }
  const joined=intervalUnion(result.events);
  assert.equal(joined.spans.length,2);
  assert.equal(joined.duration,24);
  assert.equal(timeText(0),'0 µs');
  assert.equal(timeText(.5),'500 ns');
  assert.equal(timeText(1560),'1.56 ms');
  assert.equal(timeText(1230000),'1.23 s');
});
