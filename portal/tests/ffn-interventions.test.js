import {test} from 'node:test';
import assert from 'node:assert/strict';
import {normalize, paths, profiles} from '../src/lib/ffn-interventions.js';

test('Symbolic paths match a scalar replay with disjoint powers of two', () => {
  const x=1,a=2,h=4,b=8;
  for (const action of ['keep','activation','gate']){
    const g=Number(action!=='gate'), z=action==='activation'?0:h;
    const outputs=[x+a+g*(z+b), x+a+g*z, x+g*(a+z+b)];
    assert.deepEqual(paths(action).map(row=>row.reduce((s,v,i)=>v?s+(1<<i):s,0)),outputs);
    assert.equal(paths(action)[1][3],null);
  }
  assert.throws(()=>paths('heads'));
});
test('LayerNorm and RMSNorm agree on centered input, differ on a shifted constant row', () => {
  assert.deepEqual(normalize([-1,1],true,0),[-1,1]);
  assert.deepEqual(normalize([-1,1],false,0),[-1,1]);
  assert.deepEqual(normalize([2,2],true),[0,0]);
  assert.deepEqual(normalize([2,2],false,0),[1,1]);
  const xs=[1, 3, -1, -3];
  assert.deepEqual(normalize(xs.map(x=>x+8),true),normalize(xs,true));
  assert.notDeepEqual(normalize(xs.map(x=>x+8),false),normalize(xs,false));
});
test('Moving the same perturbation before a nonuniform gate breaks translation invariance', () => {
  for(const m of ['after','before','split']) {
    for(let i=-12;i<=12;i++){
      const rows=profiles(m,i/10);
      assert.deepEqual(rows.map(r=>r.changed),[i!==0,m!=='after'&&i!==0,i!==0]);
      for(const r of rows) assert.ok(r.right.every(x=>Math.abs(x)<2.8));
    }
  }
  assert.throws(()=>profiles('before',NaN));
});
