import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { test } from 'node:test';
import { baseline, intervene, editableSnapshot, tensorSlice } from '../src/lib/wan-self-attention.js';
import { original, paired, defaults, examine, repeatProbe, budget } from '../src/lib/wan-cross-attention.js';

const require = createRequire(import.meta.url);
const core = require('../../learning_experience_core.js');
const snapshots = require('../../observation_snapshots.js');
const graphLayout = require('../../graph_layout.js');
const base = original(core);
const run = args=>paired(core,base,{...defaults,...args});
const example = run({});
const near = (x,y)=>assert.ok(Math.abs(x-y)<1e-11, x+' ≠ '+y);
const sum = xs=>xs.reduce((a,b)=>a+b,0);

test('the same G15 is carried into lesson 05, then restored with all 89 steps', () => {
  const old = baseline(core);
  const edited = intervene(core,old,2,'channel',2);
  const g15 = rec=>rec.session.trace.steps.find(step=>step.id==='after_self').values;
  assert.deepEqual(g15(old),g15(base));
  assert.deepEqual(g15(edited),g15(example.after));
  const snap = editableSnapshot(core,snapshots,graphLayout,example.after,'Wan 文本交叉注意力');
  assert.equal(snapshots.route(core,snap),'learn.html');
  const {record} = snapshots.restore(core,snap);
  assert.equal(record.id,'portal_wan-cross-attention');
  assert.equal(record.graph.nodes.length,89);
  assert.deepEqual(graphLayout.metrics(record.graph).overlap,[]);
  assert.deepEqual(record.session.trace.steps.map(s=>s.values),example.after.session.trace.steps.map(s=>s.values));
  near(tensorSlice(core,base,record,'after_cross',2).changes[2],-0.0009437314974293);
});

test('each node can be inspected, including scalar and non-contiguous tensors', () => {
  for (const step of base.session.trace.steps) {
    const i = step.values.flat(Infinity).length - 1;
    const view = tensorSlice(core,base,example.after,step.id,i);
    assert.deepEqual(view.coordinate,view.shape.map(n=>n-1));
    near(view.changes[i],view.b[i]-view.a[i]);
  }
});

test('the FP64 example has four rising scores, two rising shares and a longer row', () => {
  const v = examine(example,0,2,1);
  assert.equal(example.changed('cross_q_heads'),48);
  assert.ok(example.fixed && v.ds.every(x=>x>0));
  assert.deepEqual(v.dp.map(Math.sign),[1,1,-1,-1]);
  near(v.threshold,0.005151784297927753);
  near(v.r,-0.0011834926482665);
  near(v.z,-0.0007128030);
  near(v.y,0.0002397611508372);
  near(v.g,-0.0009437314974293);
  near(v.staleKV,0);
  near(v.tv,0.00141212973761725);
  near(v.bound,0.00041830281283297655);
  near(v.logitBound,0.0006529666480624013);
  near(v.row.before,0.0334406317544742);
  near(v.row.after,0.0334809368104529);
  assert.equal(v.row.squared.filter(x=>x<0).length,4);
  assert.ok(Math.abs(v.g)<Math.abs(v.r) && v.row.after>v.row.before);
  near(examine(run({mode:'text'}),0,2,1).staleKV,0.02018251926835407);
  near(examine(run({mode:'both'}),0,2,1).staleKV,0.02030931587839285);
});

test('Q/K/V paths and distance changes close for every position and channel', () => {
  for (let j=0; j<8; j++) for (const mode of ['video','row','text','both']) {
    const token=j%4, amount=[2,1,-2,0][Math.floor(j/2)];
    const pair = run({mode,j,token,amount});
    assert.equal(pair.fixed, !amount || mode==='row' || mode==='video');
    for (let i=0; i<8; i++) for (let d=0; d<6; d++) {
      const v = examine(pair,i,d,token);
      near(sum(v.terms),v.sn[token]);
      near(sum(v.dp),0);
      near(sum(v.readTerms),v.z);
      near(v.row.after**2-v.row.before**2,sum(v.row.squared));
      near(v.r + sum(v.paths),v.g);
      near(v.staleKV,v.paths[0]-v.y);
      v.margin.forEach((m,k)=>near(Math.exp(m)*v.old[k],v.next[k]));
      if (mode==='row') near(v.g,i===j?amount:0);
      if (mode==='text') near(v.r+v.paths[0],0);
      if (pair.fixed) {
        near(v.staleKV,0);
        assert.ok(Math.abs(v.y)<=v.bound+1e-11 && v.bound<=v.logitBound+1e-11);
      }
      if (!amount) near(v.g,0);
    }
  }
});

test('multiplicity preserves a visible repeated row and the size model has an identity case', () => {
  for (const m of [1,2,4,32,448,512]) for(let t=0;t<4;t++) {
    const probe = repeatProbe(example,0,2,t,m);
    near(probe.exact,probe.folded);
    if (m===1) near(probe.exact,probe.plain);
    if (m===4 && t===1) {
      near(probe.exact,-0.29806665149354694);
      near(probe.plain,-0.19289728236365938);
      near(probe.deleted,-0.14012417818976056);
    }
  }
  const size = budget(64);
  assert.equal(size.width,65);
  near(size.mb,50.78125);
  near(size.both,0.8536237777634);
  near(budget(512).mb,400);
  near(budget(512).fold,0);
  near(budget(512).both,budget(512).reuse);
  assert.throws(()=>run({mode:'other'}), RangeError);
  assert.throws(()=>run({token:4}), RangeError);
  assert.throws(()=>examine(example,8,0,0), RangeError);
  assert.throws(()=>repeatProbe(example,0,0,0,0),RangeError);
  assert.throws(()=>budget(513),RangeError);
  assert.throws(()=>original({...core,replayGraph:()=>({reproduced:false})}),/复跑失败/);
});
