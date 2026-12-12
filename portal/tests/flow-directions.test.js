import {test} from 'node:test';
import assert from 'node:assert/strict';
import {posterior,flowPath,priors} from '../src/lib/flow-directions.js';

// Independent reference for the transported quantile, via numerical integration.
function cdf(x) {
  const a=Math.min(9,Math.abs(x));
  const h=a/2000;
  let mass=0;
  for(let i=0;i<2000;i++) mass+=Math.exp(-(((i+.5)*h)**2)/2);
  return .5+Math.sign(x)*mass*h/Math.sqrt(2*Math.PI);
}

test('the sample stays at the same quantile of the evolving Gaussian mixture',()=>{
  for(const prior of priors) {
    const samples=flowPath(prior);
    assert.equal(samples.length,100);
    assert.equal(samples[0].x,.22);
    for(const {u,x,endpoint,velocity} of samples) {
      const mass=prior*cdf((x-u)/(1-u))+(1-prior)*cdf((x+u)/(1-u));
      assert.ok(Math.abs(mass-cdf(.22))<2e-6);
      assert.ok(Math.abs(x+(1-u)*velocity-endpoint)<1e-10);
    }
  }
});
test('same noise can reach either endpoint when the prior changes',()=>{
  assert.ok(flowPath(.3).at(-1).x<-.95);
  assert.ok(flowPath(.7).at(-1).x>.95);
  assert.equal(posterior(.5,0,.22).upper,.5);
  assert.ok(flowPath(.5)[33].velocity<0 && flowPath(.5)[65].velocity>0);
  assert.throws(()=>posterior(.5,1,0),RangeError);
});
