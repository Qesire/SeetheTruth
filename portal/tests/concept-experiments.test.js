import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { test } from 'node:test';
import { conceptExperiments, runConcept } from '../src/lib/concept-experiments.js';

const require = createRequire(import.meta.url);
const core = require('../../learning_experience_core.js');
const snapshots = require('../../observation_snapshots.js');
const catalog = require('../scripts/build.cjs').buildCatalog();

const approx = (actual, expected, tolerance = 2e-13) => {
  assert.ok(Math.abs(actual - expected) < tolerance, `${actual} ≠ ${expected}`);
};
const output = (record, step) => record.session.trace.steps.find(entry => entry.id === step).values;

test('registered concepts run three-to-five node native graphs and replay via source snapshots', () => {
  for (const [id, experiment] of Object.entries(conceptExperiments)) {
    assert.ok(catalog.concepts.some(concept => concept.id === id), id);
    assert.ok(experiment.operators.every(kind => catalog.operators.some(op => op.kind === kind)), id);
    assert.ok(experiment.courses.every(id => catalog.courses.some(course => course.id === id)), id);
    for (const input of experiment.options) {
      const { record } = runConcept(core, id, input);
      assert.ok(record.graph.nodes.length >= 3 && record.graph.nodes.length <= 5, id);
      const snapshot = snapshots.create(core, record);
      assert.equal(snapshots.route(core, snapshot), 'learn.html');
      assert.deepEqual(snapshots.restore(core, snapshot).record.graph, record.graph);
    }
  }
  assert.throws(() => runConcept(core, 'concept:rope', Infinity), /未知实验参数/);
  const { record } = runConcept(core, 'concept:rope', 4);
  const corrupted = structuredClone(snapshots.create(core, record));
  corrupted.input.nodes.find(node => node.id === 'rotation').params.offset = 1;
  assert.throws(() => snapshots.restore(core, corrupted), /differs from exported snapshot/);
});

test('large common shifts preserve probabilities and shift LSE', () => {
  const lse = 1 + Math.log1p(Math.exp(-1) + Math.exp(-3));
  for (const shift of [0, 1000, -1000]) {
    const { record } = runConcept(core, 'concept:log-sum-exp', shift);
    approx(output(record, 'lse')[0][0], lse + shift);
    const log = output(record, 'prob')[0];
    log.forEach((value, i) => approx(value, [0, 1, -2][i] - lse));
    const { record: probability } = runConcept(core, 'concept:softmax', shift);
    output(probability, 'prob')[0].forEach((value, i) => approx(value, Math.exp(log[i])));
  }
});

test('RoPE changes both sets of coordinates while preserving the dot product under a common shift', () => {
  for (const offset of [0, 1, 4]) {
    const { record } = runConcept(core, 'concept:rope', offset);
    const rotated = output(record, 'rotation');
    for (const [i, values] of rotated.entries()) {
      const angle = offset + i;
      approx(values[0], 3 * Math.cos(angle) - 4 * Math.sin(angle));
      approx(values[1], 3 * Math.sin(angle) + 4 * Math.cos(angle));
    }
    const products = output(record, 'dotProducts');
    approx(products[0][0], 25);
    approx(products[1][1], 25);
    approx(products[0][1], 25 * Math.cos(1));
    approx(products[1][0], 25 * Math.cos(1));
  }
});

test('truncating the known SVD contributes exactly the discarded singular value to the error', () => {
  const one = runConcept(core, 'concept:svd', 1);
  const two = runConcept(core, 'concept:svd', 2);
  assert.deepEqual(one.metrics.at(-1), ['Frobenius 误差', '2']);
  assert.deepEqual(two.metrics.at(-1), ['Frobenius 误差', '0']);
});

test('a fixed channel responds to the row variance, including an equal-variance control', () => {
  for (const a of [2, 1, 0, -1]) {
    const { record } = runConcept(core, 'concept:wan-layernorm', a);
    const residual = output(record, 'residual');
    assert.deepEqual(residual, [[1, 0, -1, 0], [a, 1 - a, -1, 0]]);
    const [base, changed] = output(record, 'normalized');
    approx(base[2], -1 / Math.sqrt(.5 + 1e-6));
    approx(changed[2], -1 / Math.sqrt((a * a - a + 1) / 2 + 1e-6));
    if (a === 0) {
      assert.notDeepEqual(base, changed);
      assert.equal(base[2], changed[2]);
    }
  }
});
