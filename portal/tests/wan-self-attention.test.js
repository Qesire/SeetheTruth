import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { test } from 'node:test';
import { baseline, compare, intervene, editableSnapshot } from '../src/lib/wan-self-attention.js';

const require = createRequire(import.meta.url);
const core = require('../../learning_experience_core.js');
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
