import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {MODELS,describeFloor,dependencyAt} from '../src/lib/model-tower.js';

const fixture = name => JSON.parse(readFileSync(new URL('../src/data/model-towers/' + name + '.json', import.meta.url), 'utf8'));
const wan = fixture('wan');
const h3 = fixture('h3');

test('navigation reproduces each separately sourced parameter instance', () => {
  assert.equal(MODELS.wan.layers, wan.dimensions.blocks_per_expert.value);
  assert.equal(MODELS.h3.layers, h3.model.trunkLayers);
  for (const floor of wan.expanded_dit_layers) {
    const expert = floor.expert === 'high_noise_model' ? 'high' : 'low';
    const actual = describeFloor('wan',floor.index,expert);
    assert.equal(actual.parameterScope,floor.parameter_prefix);
    assert.ok(actual.input.includes(floor.input_state));
    assert.ok(actual.output.includes(floor.output_state));
  }
  for (const floor of h3.jointTower.floors) assert.equal(describeFloor('h3',floor.index).parameterScope,floor.path);
  // The inactive expert is not an extra run of blocks in this same forward.
  assert.throws(()=>describeFloor('wan',40,'high'),RangeError);
  assert.throws(()=>describeFloor('h3',50),RangeError);
  assert.throws(()=>describeFloor('wan',0,'both'),RangeError);
  assert.throws(()=>describeFloor('unknown',0),RangeError);
  assert.throws(()=>describeFloor('wan',0.5),RangeError);
});

test('QKV and residual interfaces keep the checkpoint dimensions distinct', () => {
  assert.equal(MODELS.wan.hidden,wan.dimensions.hidden_width.value);
  assert.equal(MODELS.h3.hidden,h3.model.hiddenWidth);
  assert.equal(MODELS.h3.heads*MODELS.h3.headDim,h3.model.qkvWidth);
  assert.notEqual(MODELS.h3.hidden,h3.model.qkvWidth);
  assert.equal(MODELS.wan.ffnWidth,wan.dimensions.ffn_width.value);
  assert.equal(MODELS.h3.ffnWidth,h3.model.ffnInner);
  assert.equal(h3.model.videoRowWidth,h3.model.videoLatentChannels*h3.model.videoPatch.reduce((a,b)=>a*b,1));
});

test('fixed-input video-row dependency follows sublayer order', () => {
  assert.equal(dependencyAt('wan',0,'attention-input').directCurrentText,false);
  assert.equal(dependencyAt('wan',0,'after-attention').directCurrentText,false);
  assert.equal(dependencyAt('wan',0,'after-cross').directCurrentText,true);
  assert.equal(dependencyAt('wan',1,'attention-input').directCurrentText,true);
  // Joint attention reads cross-modal keys at layer zero; its video query was
  // already formed from the uncombined video row before that read.
  assert.equal(dependencyAt('h3',0,'attention-input').targetAudio,false);
  assert.equal(dependencyAt('h3',0,'after-attention').targetAudio,true);
  assert.equal(dependencyAt('h3',1,'attention-input').targetAudio,true);
  assert.equal(dependencyAt('h3',20,'after-ffn').sameAttentionReadsNewNeighbor,false);
  assert.equal(dependencyAt('h3',49,'after-ffn').nextLayerCanReadThisFFN,false);
  assert.equal(dependencyAt('wan',39,'after-ffn').nextLayerCanReadThisFFN,false);
});

test('last layer hands off to head and latent loop, not another expert block', () => {
  for (const id of ['wan','h3']) {
    const end = describeFloor(id,MODELS[id].layers-1);
    assert.match(end.next,/输出头/);
    assert.match(end.next,/latent/);
    assert.match(describeFloor(id,0).next,new RegExp(MODELS[id].parameterPrefix+'\\.1'));
  }
});
