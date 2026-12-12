import {test} from 'node:test';
import assert from 'node:assert/strict';
import {createRequire} from 'node:module';
import {gelu,localReader,rows,writePair} from '../src/lib/wan-write.js';

const core=createRequire(import.meta.url)('../../learning_experience_core.js');
const read=localReader(core);
const car=Array.from({length:8},(_,i)=>i===rows.car);
const none=car.map(()=>false), all=car.map(()=>true);
const close=(x,y)=>assert.ok(Math.abs(x-y)<1e-10,x+' differs from '+y);
const vec=(x,y)=>{assert.equal(x.length,y.length);x.forEach((v,i)=>close(v,y[i]));};

test('One G17 edit stays local through G20, then the lamp can read it',()=>{
  assert.deepEqual(read('input','on').flags,
    {input:car,hidden:car,gated:car,output:car,next:all});
  const closed=read('input','off');
  assert.deepEqual(closed.flags,{input:car,hidden:car,gated:none,output:car,next:all});
  for (const pass of [closed.base,closed.variant]) {
    assert.deepEqual(pass.output,pass.input);
    assert.ok(pass.gated.flat().every(x=>x===0));
  }
});

test('A G19-only intervention has no shortcut when the effective FFN gate is zero',()=>{
  assert.deepEqual(read('hidden','on').flags,
    {input:none,hidden:car,gated:car,output:car,next:all});
  assert.deepEqual(read('hidden','off').flags,
    {input:none,hidden:car,gated:none,output:none,next:none});
});

test('A common shift survives along the skip but both LayerNorms remove it from the reads',()=>{
  for (const gate of ['on','off']) {
    const {flags,base,variant}=read('shift',gate);
    assert.deepEqual(flags,{input:car,hidden:none,gated:none,output:car,next:none});
    vec(variant.output[rows.car],base.output[rows.car].map(v=>v+1));
  }
  assert.throws(()=>read('unknown','off'),RangeError);
});

test('Synthetic GELU agrees with the Wan graph, including negative inputs',()=>{
  const block=core.openPreset('nd_wan_i2v_full_block',{numeric:true});
  const flat=id=>block.session.trace.steps.find(s=>s.id===id).values.flat(Infinity);
  const pre=flat('ffn_up_bias');
  assert.ok(pre.some(x=>x<0) && pre.some(x=>x>0));
  vec(pre.map(gelu),flat('ffn_act4d'));
});

test('Two opposite W2 columns cancel as a pair but deleting either one changes the output',()=>{
  const first=writePair({drop:'first'}), second=writePair({drop:'second'}), both=writePair();
  assert.ok(Math.hypot(...first.difference)>1);
  vec(first.difference,second.difference.map(x=>-x));
  vec(both.difference,[0,0]);
  vec(both.full.output,both.cut.output);
  // Both channels removed leaves b2, then the shortcut g is added.
  vec(both.cut.raw,[.2,.3]);
  vec(both.cut.output,[.6,-.3]);
  const same=writePair({direction:'same'});
  vec(same.h,both.h);
  vec(same.difference,first.difference.map(x=>2*x));
  assert.ok(writePair({strength:2}).difference[0]<0);
  assert.ok(writePair({strength:1}).difference[0]>0);
});

test('Output gate acts after projection and the shared bias cancels from full minus ablated',()=>{
  const g=[.4,-.6],b=[.2,.3];
  for (const drop of ['first','second','both']) for (const direction of ['same','opposite'])
    for (const strength of [0,.4,1.5,2]) for (const [gate,a] of Object.entries({on:[1,1],narrow:[.1,1],off:[0,0]})) {
      const {terms,full,cut,before,difference}=writePair({strength,direction,drop,gate});
      for (const d of [0,1]) {
        close(full.raw[d],b[d]+terms[0][d]+terms[1][d]);
        close(cut.raw[d],b[d]+(drop==='first'?terms[1][d]:drop==='second'?terms[0][d]:0));
        for (const run of [full,cut]) close(run.output[d],g[d]+a[d]*run.raw[d]);
        close(before[d],full.raw[d]-cut.raw[d]);
        close(difference[d],a[d]*before[d]);
      }
    }
  for (const invalid of [{gate:'open'},{strength:NaN},{strength:4},{drop:'all'},{direction:'up'}])
    assert.throws(()=>writePair(invalid),RangeError);
});
