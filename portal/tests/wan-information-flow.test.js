import assert from 'node:assert/strict';
import { test } from 'node:test';
import { requiredNodes } from '../src/lib/functional-timeline.js';
import { firstQkvShare, onePass, steps, tokenBudget, traceStep, witness } from '../src/lib/wan-information-flow.js';

test('state boundaries distinguish a new prompt from re-running with it', () => {
  assert.deepEqual(steps.map(s => s.expert), ['H', 'H', 'L', 'L']);
  assert.equal(steps.reduce((sum, s) => sum + s.h, 0), 1);
  assert.equal(steps[3].h / steps[0].h, 10);
  for (const { k, expert, sigma } of steps) {
    const t = 1 - k / 4;
    assert.equal(sigma, Math.fround(5 * t / (1 + 4 * t)));
    const rows = traceStep(k);
    const row = name => rows.find(r => r.id === name);
    assert.deepEqual(row('fixed').reach, ['none', 'here', 'none', 'none']);
    assert.deepEqual(row('kv').reach, ['none', 'none', 'here', 'none']);
    assert.equal(row('norm').reach[3], 'none');
    assert.equal(row('ada').reach[3], 'here');
    assert.deepEqual(row('qkv').reach, ['here', 'here', k ? 'history' : 'none', 'here']);
    assert.deepEqual(row('write').reach, Array(4).fill('here'));
    for (const target of ['fixed', 'kv', 'qkv']) assert.ok(row(target).reads.includes(expert + ' 专家参数'));
    for (const {id, reach} of rows) {
      reach.forEach((kind, i) => {
        const path = witness(k, id, i).map(vertex => vertex.id);
        assert.equal(path.length > 0, kind !== 'none');
        if (kind === 'history') assert.ok(path.includes('write' + (k - 1)) && path.includes('x' + k));
        if (kind === 'here') assert.ok(!path.includes('write' + (k - 1)));
      });
    }
  }
  assert.throws(() => traceStep(4), RangeError);
  assert.throws(() => witness(0, 'missing', 1), RangeError);
  assert.throws(() => requiredNodes(['missing'], new Map()), RangeError);
  assert.ok(requiredNodes(['videoNext']).has('audioIn')); // original shared-sequence lesson
});

test('compare the four-call model with an independent sum by operator', () => {
  function operatorSum(n) {
    const d = 5120, m = 13824, l = 512;
    const self = 4 * n * d ** 2 + 2 * n ** 2 * d;
    const cross = 2 * (n + l) * d ** 2 + 2 * n * l * d;
    const ffn = 2 * n * d * m;
    return 40 * (self + cross + ffn);
  }
  assert.equal(onePass, 797039244083200);
  assert.equal((firstQkvShare * 100).toFixed(4), '0.3125');
  for (const covered of [0, 1, 2, 3, 4]) {
    for (const rho of [.25, .5, .6, .75, 1]) {
      const budget = tokenBudget(rho, covered);
      const reference = (4 - covered) * operatorSum(31668) + covered * operatorSum(31668 * rho);
      assert.ok(Math.abs(budget.total - reference) < 2);
      assert.equal(budget.remaining[2], 4 * 40 * 2 * 512 * 5120 ** 2);
      if (rho === 1 || !covered) assert.equal(budget.saved, 0);
    }
  }
  assert.deepEqual([4, 3, 2].map(k => (100 * tokenBudget(.5, k).saved).toFixed(2)), ['62.82', '47.11', '31.41']);
  for (const args of [[NaN, 2], [0, 4], [.5, -1], [1.1, 0], [.5, 5], [.5, 1.5]]) {
    assert.throws(() => tokenBudget(...args), RangeError);
  }
});
