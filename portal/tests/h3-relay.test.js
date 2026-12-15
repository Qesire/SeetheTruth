import assert from 'node:assert/strict';
import {test} from 'node:test';
import {traceOrder, traceRelay, relayLink} from '../src/lib/h3-relay.js';

test('only the serial FFN can read this block’s new attention result', () => {
  const {h3,hunyuan} = traceOrder('feed');
  assert.equal(h3.reachable,true);
  assert.deepEqual(h3.active,['read','write','feed']);
  assert.equal(hunyuan.reachable,false);
  assert.deepEqual(hunyuan.active,[]);
  assert.ok(hunyuan.edges.some(e=>e.from==='input' && e.to==='feed' && !e.active));
  assert.ok(!hunyuan.edges.some(e=>e.from==='read' && e.to==='feed'));
});

test('both blocks can pass through the changed readout without using the MLP', () => {
  for (const target of ['out','next']) {
    const {h3,hunyuan} = traceOrder(target);
    for(const path of [h3,hunyuan]) {
      assert.ok(path.reachable);
      assert.equal(path.active.includes('next'),target==='next');
      assert.ok(!path.active.includes('input'));
    }
    assert.ok(h3.edges.some(e=>e.from==='write' && e.to==='out' && e.active));
    assert.ok(h3.edges.some(e=>e.from==='feed' && e.to==='out' && e.active));
    assert.ok(hunyuan.edges.some(e=>e.from==='read' && e.to==='mix' && e.active));
    assert.ok(!hunyuan.active.includes('feed'));
  }
});

test('an additional dense block lets every source reach both targets', () => {
  for(const source of ['video','audio','text']) {
    const path=traceRelay(source,'penultimate');
    assert.deepEqual(path.receivers,[true,true,true]);
    assert.deepEqual(path.predictions,[true,true]);
  }
});

test('last-layer row-wise output selection preserves only the corresponding target', () => {
  for(const source of ['video','audio','text']) {
    const path=traceRelay(source,'last');
    assert.deepEqual(path.receivers,[source==='video',false,source==='audio']);
    assert.deepEqual(path.predictions,[source==='video',source==='audio']);
  }
});

test('arrows use distinct receivers; invalid controls fail before showing a route', () => {
  for (const source of ['video','audio','text']) {
    const links=[0,1,2].map(i=>relayLink(source,i));
    assert.equal(new Set(links).size,3);
    assert.ok(links.every(d=>!d.includes('NaN')));
  }
  assert.throws(()=>traceOrder('input'), RangeError);
  assert.throws(()=>traceRelay('frame','last'),RangeError);
  assert.throws(()=>traceRelay('text','first'),RangeError);
  assert.throws(()=>relayLink('video',3),RangeError);
});
