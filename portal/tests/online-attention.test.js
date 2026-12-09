import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { test } from 'node:test';
import { exampleInput, runAttention } from '../src/lib/online-attention.js';

const require = createRequire(import.meta.url);
const core = require('../../learning_experience_core.js');
const { native } = require('../scripts/build.cjs').buildCatalog().experiments
  .find(item => item.id === 'experiment:online-attention');

test('matches whole-row attention across tile boundaries and large scores', () => {
  for (const steep of [false, true]) {
    const { q, k, v } = exampleInput(1, steep);
    for (const chunk of [1, 2, 3, 4, 5, 6]) {
      const { accepted, prefixes, error, lastMerge } = runAttention(core, native, chunk, steep);
      assert.equal(prefixes.length, Math.ceil(k.length / chunk));
      assert.equal(accepted.engine, native.source);
      assert.ok(error < 2e-14, String(error));
      assert.equal(core.replay(accepted).reproduced, true);
      for (const [i, prefix] of prefixes.entries()) {
        const count = Math.min((i + 1) * chunk, k.length);
        assert.deepEqual(prefix.inputSnapshot, { q, k: k.slice(0, count), v: v.slice(0, count), chunk });
      }
      if (chunk === k.length) {
        assert.equal(lastMerge, null);
      } else {
        const previousEnd = Math.floor((k.length - 1) / chunk) * chunk;
        const scores = k.map(key => q[0][0] * key[0] / Math.SQRT2);
        const before = Math.max(...scores.slice(0, previousEnd));
        const after = Math.max(...scores);
        assert.deepEqual(lastMerge, { before, after, scale: Math.exp(before - after) });
      }
      if (steep) {
        assert.ok(Math.abs(accepted.value.output[0][0] - v.at(-1)[0]) < 1e-290);
        assert.equal(accepted.value.output[0][1], v.at(-1)[1]);
      }
    }
  }
});

test('two batches with different weight units give the worked weighted average', () => {
  const { value } = core.executeLab(native.lab, native.action, {
    q: [[1]], k: [[0], [Math.log(4)]], v: [[2], [6]], chunk: 1,
  });
  assert.deepEqual(value.output, [[5.2]]);
  assert.equal(value.rows[0].normalizer, 1.25);
});

test('rejects invalid tile lengths before returning any evidence', () => {
  for (const chunk of [0, 2.5, 17, Infinity]) {
    assert.throws(() => runAttention(core, native, chunk, false), /attention dimensions|non-finite/);
  }
});
