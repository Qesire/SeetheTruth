import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { test } from 'node:test';
import { baseline, compare, intervene, editableSnapshot, condition, headProbe, inspectEdge, mergeProbe, propagation, tensorSlice } from '../src/lib/wan-self-attention.js';

const require = createRequire(import.meta.url);
const core = require('../../learning_experience_core.js');
const nd = require("../../nd_tensor.js");
const snapshots = require('../../observation_snapshots.js');
const graphLayout = require('../../graph_layout.js');
const before = baseline(core);
const near = (x, y) => assert.ok(Math.abs(x - y) < 1e-11, x + ' ≠ ' + y);

test('one changed key rescales every untouched key by the same denominator', () => {
  for (let j = 0; j < 8; j++) {
    const after = intervene(core, before, j, 'channel', 2);
    for (let i = 0; i < 8; i++) {
      for (let d = 0; d < 6; d++) {
        const diff = compare(before, after, i, d);
        const { a, b } = diff;
        near(diff.valueTerm, b.prob[j] * (b.value[j] - a.value[j]));
        near(diff.residualDelta, diff.write + (i === j && d === 0 ? 2 : 0));
        if (i === j) continue;
        const factor = Math.exp(b.logits[j] - a.logits[j]);
        const Z = 1 + a.prob[j] * (factor - 1);
        for (let k = 0; k < 8; k++) {
          if (k !== j) near(a.logits[k], b.logits[k]);
          near(b.prob[k], a.prob[k] * (j === k ? factor : 1) / Z);
        }
        near(diff.weightTerm, (b.prob[j] - a.prob[j]) / (1 - a.prob[j]) * (a.value[j] - a.context));
      }
    }
  }
});

test('the selected query can change too, and the published example survives handoff', () => {
  const edited = intervene(core, before, 2, 'channel', 2);
  const snapshot = editableSnapshot(core, snapshots, graphLayout, edited);
  assert.equal(snapshots.route(core, snapshot), 'learn.html');
  const {record} = snapshots.restore(core, snapshot);
  assert.equal(record.graph.nodes.length, 51);
  assert.deepEqual(graphLayout.metrics(record.graph).overlap, []);
  assert.deepEqual(record.session.trace.steps.map(step => step.values),
    edited.session.trace.steps.map(step => step.values));
  assert.equal(record.id, 'portal_wan-self-attention');
  assert.equal(compare(before, record, 2, 2).scoresChanged, 8);
  const d = compare(before, record, 0, 2);
  assert.deepEqual([d.scoresChanged, d.weightsChanged], [1, 8]);
  assert.deepEqual([d.a.prob[2], d.b.prob[2]].map(p => (100 * p).toFixed(2)), ['3.21', '14.36']);
  assert.deepEqual([d.weightTerm, d.valueTerm, d.contextDelta, d.residualDelta].map(x => x.toFixed(5)),
    ['-0.07471', '0.14228', '0.06756', '-0.00118']);
  const stale = structuredClone(snapshot);
  stale.input.nodes.find(n => n.id === 'attention_input').params.values[0][0][2][0] += 1;
  assert.throws(() => snapshots.restore(core, stale));
});

test('a common channel shift survives only on the residual bypass', () => {
  for (const amount of [-2, 0, 1, 2]) {
    const after = intervene(core, before, 4, 'row', amount);
    for (let i = 0; i < 8; i++) {
      for (let d = 0; d < 6; d++) {
        const diff = compare(before, after, i, d);
        assert.deepEqual([diff.scoresChanged, diff.weightsChanged], [0, 0]);
        near(diff.contextDelta, 0);
        near(diff.write, 0);
        near(diff.residualDelta, i === 4 ? amount : 0);
      }
    }
  }
  for (const args of [[8, 'row', 2], [0, 'other', 1], [1, 'channel', NaN]]) {
    assert.throws(() => intervene(core, before, ...args), RangeError);
  }
  assert.throws(() => compare(before, before, 0, 6), RangeError);
  assert.throws(() => baseline({...core, replayGraph: () => ({ reproduced: false })}), /复跑失败/);
});

test('every illustrated contraction reconstructs its source across the complete video grid', () => {
  for (let j=0; j<8; j++) {
    const after=intervene(core,before,j,'channel',2);
    for (let i=0; i<8; i++) for (let d=0; d<6; d++) {
      const view=inspectEdge(before,after,i,j,d);
      const {diff, next, old}=view;
      const {a,b}=diff;
      const alternateW = b.value.reduce((s,v,k)=>s+(b.prob[k]-a.prob[k])*v,0);
      const alternateV = a.prob.reduce((s,p,k)=>s+p*(b.value[k]-a.value[k]),0);
      near(alternateW+alternateV, diff.contextDelta);
      near(view.weights.reduce((s,x)=>s+x,0),diff.weightTerm);
      near(view.values.reduce((s,x)=>s+x,0),diff.valueTerm);
      near(view.contributions.reduce((s,x)=>s+x,0),b.projected-a.projected);
      near(mergeProbe(nd,view,'live').restored,b.context);
      for (const role of ['q','k','v']) {
        const dx = next.u.map((u,c)=>u-old.u[c]);
        const dp = dx.reduce((s,x,c)=>s+x*next.projections[role].weights[c],0);
        near(dp,next.projections[role].vector[d]-old.projections[role].vector[d]);
      }
    }
  }
});

test('paired rotation and gate controls affect the right nodes, even after handoff', () => {
  const baselineEdit=intervene(core,before,2,'channel',2);
  const first=inspectEdge(before,baselineEdit,0,2,2);
  near(first.diff.a.logits[2],.6401280219931077);
  near(first.projected,.00363678377225);
  near(first.diff.a.gate,-.32542287976975);
  near(first.contributions[5],-.00821239324886);
  for (const rotate of [false,true]) for (const gate of [-1,0,1]) {
    const ref=condition(core,before,rotate,gate);
    const edit=intervene(core,ref,2,'channel',2);
    const view=inspectEdge(ref,edit,0,2,2);
    near(view.diff.b.logits[2],rotate?2.260128624721773:2.5975246182368417);
    near(view.diff.b.gate,gate*first.diff.b.gate);
    near(view.diff.write,gate*(rotate?-.001183492648266:.0007716376667156));
    if (!rotate) for (const axis of view.next.axes) near(axis.raw,axis.rotated);
    if (!gate) near(compare(ref,edit,2,0).residualDelta,2);
    const snap=editableSnapshot(core,snapshots,graphLayout,edit);
    const restored=snapshots.restore(core,snap).record;
    near(compare(ref,restored,0,2).residualDelta,view.diff.residualDelta);
    assert.deepEqual(graphLayout.metrics(restored.graph).overlap,[]);
  }
  assert.throws(()=>condition(core,before,1,2),RangeError);
});

test('different normalization and merge rules have discriminating controls', () => {
  assert.deepEqual(headProbe(nd,1).full,headProbe(nd,1).local);
  const probe=headProbe(nd,3);
  near(probe.full[0],1/Math.sqrt(5+1e-6));
  near(probe.local[0],1/Math.sqrt(1+1e-6));
  assert.throws(()=>headProbe(nd,-1),RangeError);
  const equal=mergeProbe(nd,null,'equal'), skew=mergeProbe(nd,null,'skew');
  near(equal.naive,2.5);
  near(equal.counted,2);
  near(equal.mass,skew.mass);
  near(skew.corrected,2);
  near(skew.restored,5/3);
  const edit=intervene(core,before,2,'channel',2);
  const live=mergeProbe(nd,inspectEdge(before,edit,0,2,2),'live');
  assert.deepEqual([live.naive,live.counted,live.corrected,live.restored].map(x=>x.toFixed(5)),
    ['0.65476','0.70102','0.70376','0.69820']);
});

test('all 51 native tensors support a paired coordinate including permuted views and scalar loss', () => {
  const edit=intervene(core,before,2,'channel',2);
  const steps=edit.session.trace.steps;
  assert.equal(steps.length,51);
  for (const step of steps) {
    const values=step.values.flat(Infinity);
    const index=values.length-1;
    const got=tensorSlice(core,before,edit,step.id,index);
    assert.deepEqual(got.coordinate,step.shape.map(x=>x-1));
    near(got.b[index],values[index]);
  }
  assert.throws(()=>tensorSlice(core,before,edit,'out',48),RangeError);
  assert.throws(()=>tensorSlice(core,before,edit,'unknown',0),RangeError);
});

test('propagation map distinguishes changed elements in local rows, scores and probabilities', () => {
  const trace = (mode,amount) => propagation(inspectEdge(before,intervene(core,before,2,mode,amount),0,2,2));
  const phases = Object.fromEntries(trace('channel',2).map(x=>[x.id,x.counts]));
  assert.deepEqual(phases.attention_input,[0,0,1,0,0,0,0,0]);
  assert.deepEqual(phases.q_heads,[0,0,6,0,0,0,0,0]);
  assert.deepEqual(phases.scaled,[1,1,8,1,1,1,1,1]);
  assert.deepEqual(phases.prob,Array(8).fill(8));
  assert.deepEqual(trace('row',2).filter(x=>x.counts.some(Boolean)).map(x=>x.id),['attention_input','after_self']);
  assert.ok(trace('channel',0).every(x=>x.counts.every(n=>n===0)));
});
