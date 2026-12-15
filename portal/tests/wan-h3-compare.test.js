import { test } from 'node:test';
import assert from 'node:assert/strict';
import { compareReach, explanations, moments, sources, states } from '../src/lib/wan-h3-compare.js';

test('changing a text feature reaches Wan video only after the first self-attention', () => {
  const { wan, h3 } = compareReach('text');
  assert.deepEqual(wan.video, ['waiting', 'cross', 'history']);
  assert.deepEqual(h3.video, ['direct', 'residual', 'history']);
  assert.deepEqual(h3.audio, h3.video);
  assert.deepEqual(wan.text, ['external', 'external', 'condition']);
});

test('the text hidden state can carry video or audio into another H3 block, then resets', () => {
  assert.deepEqual(compareReach('video').wan.video, ['direct', 'residual', 'history']);
  assert.deepEqual(compareReach('video').wan.text, ['external', 'external', 'condition']);
  for (const { id } of sources) {
    const { h3 } = compareReach(id);
    assert.deepEqual(h3.text, ['direct', 'residual', 'condition']);
    assert.deepEqual(h3.video, ['direct', 'residual', 'history']);
    assert.deepEqual(h3.audio, h3.video);
  }
  const audio = compareReach('audio');
  assert.deepEqual(audio.wan.video, ['absent', 'absent', 'absent']);
  assert.deepEqual(audio.wan.text, audio.wan.video);
});

test('each intervention has a complete, independent reading in every column', () => {
  for (const { id } of sources) {
    const view = compareReach(id);
    for (const model of Object.values(view)) {
      for (const path of Object.values(model)) {
        assert.equal(path.length, moments.length);
        for (const state of path) assert.ok(states[state]);
      }
    }
    for (const moment of moments) assert.ok(explanations[id][moment.id]);
    view.h3.video[0] = 'absent';
    assert.equal(compareReach(id).h3.video[0], 'direct');
  }
  assert.throws(() => compareReach('other'), RangeError);
});
