import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, readdirSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

const data = JSON.parse(readFileSync(new URL('../src/data/receiver-lookahead-results.json', import.meta.url), 'utf8'));
const expectedIds = ['none', 'single_first', 'single_fifth', 'pair_first_fifth', 'three_spread_rows', 'six_alternating', 'six_first', 'all'];
const groupKeys = ['context', 'reference', 'audio_L', 'audio_R'];
const panelFields = {
  'data-completed-rows': 'completed_rows',
  'data-completed-fraction': 'completed_fraction',
  'data-missing-pairs': 'missing_qk_pairs_over_all_heads',
  'data-video-error': 'current_video_state_dense_error_norm',
  'data-attention-error': 'next_protected_attention_dense_error_norm',
  'data-block-error': 'next_protected_block_dense_error_norm',
  'data-attention-change': 'next_protected_attention_change_norm',
  'data-block-change': 'next_protected_block_change_norm',
  'data-ledger-attention-error': 'ledger_attention_recompute_max_abs_error',
  'data-ledger-block-error': 'ledger_block_recompute_max_abs_error',
};
const groupFields = {
  'data-attention-error': 'attention_dense_error_norm',
  'data-block-error': 'block_dense_error_norm',
  'data-attention-change': 'attention_change_norm',
  'data-block-change': 'block_change_norm',
};

function finite(value, label) {
  assert.equal(typeof value, 'number', `${label} must be a recorded number`);
  assert.ok(Number.isFinite(value), `${label} must be finite`);
}

function assertReadableRecord(record) {
  assert.equal(record.schema_version, 1);
  assert.equal(record.dtype, 'float64');
  assert.match(record.scope, /no H3\/Wan checkpoint/);
  assert.match(record.source_model, /7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/);
  assert.match(record.source_sha256, /^[a-f\d]{64}$/);
  assert.equal(record.all_passed, true);
  assert.equal(record.records_contract.read_only_precomputed, true);
  assert.equal(record.records_contract.sets_chosen_before_evaluation, true);
  assert.equal(record.records_contract.monotone_curve_claimed, false);
  assert.match(record.records_contract.dense_target_scope, /same current input/);
  assert.match(record.records_contract.effect_vs_benefit, /not generally online-known/);
  assert.deepEqual(record.records_contract.record_ids, expectedIds);
  assert.deepEqual(record.records.map((row) => row.id), expectedIds);
  assert.equal(record.shape.protected_tokens, 7);
  assert.equal(record.shape.video_tokens, 12);
  for (const row of record.records) {
    for (const field of Object.values(panelFields)) {
      finite(row[field], `${row.id}/${field}`);
      assert.ok(row[field] >= 0, `${row.id}/${field} must be nonnegative`);
    }
    assert.equal(row.completed_rows, row.original_video_row_ids.length);
    assert.equal(row.completed_fraction, row.completed_rows / record.shape.video_tokens);
    assert.equal(new Set(row.original_video_row_ids).size, row.completed_rows);
    assert.ok(row.original_video_row_ids.every((id) => Number.isInteger(id) && id >= record.shape.protected_tokens && id < record.shape.protected_tokens + record.shape.video_tokens));
    assert.deepEqual(Object.keys(row.groups), groupKeys);
    const protectedIds = [];
    for (const key of groupKeys) {
      const group = row.groups[key];
      assert.ok(group.original_protected_row_ids.length > 0);
      protectedIds.push(...group.original_protected_row_ids);
      for (const field of Object.values(groupFields)) {
        finite(group[field], `${row.id}/${key}/${field}`);
        assert.ok(group[field] >= 0);
      }
    }
    assert.deepEqual(protectedIds, Array.from({ length: record.shape.protected_tokens }, (_, i) => i));
  }
  assert.equal(record.records[0].completed_rows, 0);
  assert.equal(record.records.at(-1).completed_rows, record.shape.video_tokens);
  assert.ok(record.records.at(-1).next_protected_block_dense_error_norm < 1e-12);
  assert.equal(record.checks.receiver_frontier.protected_next_query_max_abs_error, 0);
  assert.ok(record.checks.positive_receiver_energy.positive_sample_minimum_curvature > 0);
  assert.ok(record.checks.negative_denominator_counterexample.cv_Z_possible_outcomes.some((value) => value < 0));
  assert.notEqual(record.checks.row_sampling_components.one_draw_ratio_bias, 0);
  assert.match(record.checks.positive_receiver_energy.scope, /detached target\/proposal/);
}

function htmlFiles(directory) {
  return readdirSync(directory, { withFileTypes: true }).flatMap((entry) => {
    const path = join(directory, entry.name);
    return entry.isDirectory() ? htmlFiles(path) : entry.name.endsWith('.html') ? [path] : [];
  });
}

function decode(value) {
  return value.replace(/&quot;|&#34;|&#x22;/g, '"').replace(/&#39;|&#x27;/g, "'").replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&amp;/g, '&');
}

function attributes(tag) {
  return Object.fromEntries([...tag.matchAll(/([\w:-]+)="([^"]*)"/g)].map(([, key, value]) => [key, decode(value)]));
}

function renderedComponents() {
  const directory = fileURLToPath(new URL('../dist/questions/', import.meta.url));
  const matches = htmlFiles(directory).flatMap((path) => {
    const html = readFileSync(path, 'utf8');
    return [...html.matchAll(/<receiver-lookahead-evidence\b[^>]*>[\s\S]*?<\/receiver-lookahead-evidence>/g)].map((match) => ({ path, html: match[0] }));
  });
  assert.ok(matches.length > 0, 'Build the registered receiver-lookahead lesson before running its HTML evidence tests.');
  return matches;
}

function assertNumberAttribute(actual, key, expected, label) {
  assert.ok(Object.hasOwn(actual, key), `${label}: missing ${key}`);
  assert.equal(Number(actual[key]), expected, `${label}: ${key} must match the recorded value`);
}

function assertPanelMatches(tag, html, row, index) {
  const actual = attributes(tag);
  assert.equal(actual['data-set-id'], row.id);
  assertNumberAttribute(actual, 'data-refinement-index', index, row.id);
  assert.deepEqual(JSON.parse(actual['data-original-video-row-ids']), row.original_video_row_ids);
  for (const [attribute, field] of Object.entries(panelFields)) assertNumberAttribute(actual, attribute, row[field], row.id);
  const groups = [...html.matchAll(/<tr\b[^>]*data-group="[^"]+"[^>]*>/g)].map((match) => attributes(match[0]));
  assert.deepEqual(groups.map((group) => group['data-group']), groupKeys);
  for (const group of groups) {
    const expected = row.groups[group['data-group']];
    assert.deepEqual(JSON.parse(group['data-original-protected-row-ids']), expected.original_protected_row_ids);
    for (const [attribute, field] of Object.entries(groupFields)) assertNumberAttribute(group, attribute, expected[field], `${row.id}/${group['data-group']}`);
  }
}

test('receiver data retains eight fixed sets, local target scope, source groups and failure evidence', () => {
  assertReadableRecord(data);
});

test('receiver data rejects missing sets, merged channels, fabricated values and monotonicity claims', () => {
  const missing = structuredClone(data);
  missing.records.pop();
  assert.throws(() => assertReadableRecord(missing));
  const merged = structuredClone(data);
  delete merged.records[0].groups.audio_R;
  assert.throws(() => assertReadableRecord(merged));
  const invalid = structuredClone(data);
  invalid.records[0].next_protected_block_dense_error_norm = 'unknown';
  assert.throws(() => assertReadableRecord(invalid));
  const monotone = structuredClone(data);
  monotone.records_contract.monotone_curve_claimed = true;
  assert.throws(() => assertReadableRecord(monotone));
  const position = structuredClone(data);
  position.records[1].original_video_row_ids = [0];
  assert.throws(() => assertReadableRecord(position));
});

test('built receiver panels and scatter points preserve every saved refinement and group', () => {
  for (const { path, html } of renderedComponents()) {
    const root = attributes(html.match(/^<receiver-lookahead-evidence\b[^>]*>/)[0]);
    assert.equal(root['data-source-sha256'], data.source_sha256, path);
    assertNumberAttribute(root, 'data-record-count', 8, path);
    assert.match(html, /未使用 H3 或 Wan checkpoint/);
    assert.match(html, /同一个当前层入口/);
    assert.match(html, /effect/);
    assert.match(html, /benefit/);
    assert.match(html, /不构成优化得到的单调曲线/);
    const panels = [...html.matchAll(/<section\b([^>]*data-refinement-panel[^>]*)>([\s\S]*?)<\/section>/g)];
    assert.equal(panels.length, 8, path);
    assert.equal(panels.filter((panel) => !/\bhidden(?:=|\s|$)/.test(panel[1])).length, 1, 'one panel must be readable without JavaScript');
    panels.forEach((panel, index) => assertPanelMatches(panel[1], panel[2], data.records[index], index));
    const options = [...html.matchAll(/<option\b[^>]*value="(\d+)"[^>]*>/g)];
    assert.deepEqual(options.map((match) => Number(match[1])), data.records.map((_, index) => index));
    const points = [...html.matchAll(/<circle\b[^>]*data-recorded-set="[^"]+"[^>]*>/g)].map((match) => attributes(match[0]));
    assert.equal(points.length, 8);
    points.forEach((point, index) => {
      const row = data.records[index];
      assert.equal(point['data-recorded-set'], row.id);
      assertNumberAttribute(point, 'data-video-error', row.current_video_state_dense_error_norm, row.id);
      assertNumberAttribute(point, 'data-receiver-error', row.next_protected_block_dense_error_norm, row.id);
    });
    assert.doesNotMatch(html, /<polyline\b/, 'fixed refinement sets must not be rendered as a monotonic curve');
    assert.throws(() => assertPanelMatches(panels[0][1].replace(/data-block-error="[^"]+"/, 'data-block-error="123456"'), panels[0][2], data.records[0], 0));
    assert.throws(() => assertPanelMatches(panels[0][1], panels[0][2].replace('data-group="audio_R"', 'data-group="audio_L"'), data.records[0], 0));
  }
});

test('built receiver invariants, training energy and nonmonotone counterexample match source checks', () => {
  const checks = data.checks;
  const invariants = {
    'protected-state': checks.receiver_frontier.protected_state_max_abs_error,
    'next-query': checks.receiver_frontier.protected_next_query_max_abs_error,
    'row-completion': checks.missing_edge_row_completion.repaired_state_max_abs_error,
    'finite-attention': checks.finite_next_receiver_update.attention_output_max_abs_error,
    'finite-block': checks.finite_next_receiver_update.whole_protected_block_state_max_abs_error,
    'all-rows': checks.all_row_additive_dense_target.attention_output_max_abs_error,
  };
  const energy = {
    'positive-curvature': checks.positive_receiver_energy.positive_sample_minimum_curvature,
    'energy-expectation': checks.positive_receiver_energy.positive_loss_exact_expectation_error,
    'gradient-expectation': checks.positive_receiver_energy.positive_gradient_exact_expectation_error,
    'dense-stationary': checks.positive_receiver_energy.gradient_at_dense_output,
    'ratio-bias': checks.row_sampling_components.one_draw_ratio_bias,
  };
  const counterexample = {
    dense: checks.cancellation_and_nonmonotone_repair.dense_output,
    provisional: checks.cancellation_and_nonmonotone_repair.provisional_output,
    'single-repair': checks.cancellation_and_nonmonotone_repair.after_repairing_only_first_row,
    'later-readout': checks.cancellation_and_nonmonotone_repair.later_readout_of_the_previously_cancelling_difference,
  };
  for (const { html } of renderedComponents()) {
    for (const [attribute, expected] of [['data-check', invariants], ['data-energy-check', energy], ['data-counterexample', counterexample]]) {
      const rows = [...html.matchAll(new RegExp(`<tr\\b[^>]*${attribute}="[^\"]+"[^>]*>`, 'g'))].map((match) => attributes(match[0]));
      assert.deepEqual(rows.map((row) => row[attribute]), Object.keys(expected));
      for (const row of rows) assertNumberAttribute(row, 'data-recorded-value', expected[row[attribute]], row[attribute]);
    }
    const negative = attributes(html.match(/<p\b[^>]*data-negative-denominator-outcomes="[^"]+"[^>]*>/)[0]);
    assert.deepEqual(JSON.parse(negative['data-negative-denominator-outcomes']), checks.negative_denominator_counterexample.cv_Z_possible_outcomes);
    assert.match(html, /没有验证完整模型参数梯度/);
    assert.match(html, /未解码真实音频/);
  }
});
