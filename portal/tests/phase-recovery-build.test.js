import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, readdirSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

const data = JSON.parse(readFileSync(new URL('../src/data/phase-recovery-results.json', import.meta.url), 'utf8'));
const cubatureId = 'original_token_positive_cubature_at_query_anchors';
const harmonicId = 'single_plane_prototype_bessel_and_positive_fejer_recovery';
const cubature = data.witnesses.find((w) => w.id === cubatureId);
const harmonic = data.witnesses.find((w) => w.id === harmonicId);
const scalarFields = ['Z', 'U', 'o', 'do_dq'];
const methodFields = [...scalarFields, 'abs_output_error', 'relative_partition_error'];

function finite(value, label) {
  assert.equal(typeof value, 'number', `${label} must be a recorded number`);
  assert.ok(Number.isFinite(value), `${label} must be finite`);
}

function assertReadableRecord(record) {
  assert.equal(record.schema_version, 1);
  assert.equal(record.evidence_type, 'executed_independent_synthetic_cpu_algebra_witnesses');
  assert.equal(record.interactive_series_contract.read_only_precomputed, true);
  assert.match(record.source_sha256, /^[a-f\d]{64}$/);
  assert.equal(record.dtype, 'float64');
  assert.match(record.model_scope, /No H3\/Wan checkpoint/);
  assert.equal(record.interactive_series.length, 9);
  assert.deepEqual(record.interactive_series.map((row) => row.q), record.interactive_series_contract.query_grid);
  assert.equal(new Set(record.interactive_series.map((row) => row.q)).size, 9);
  for (const row of record.interactive_series) {
    finite(row.q, 'query');
    for (const field of scalarFields) finite(row.dense[field], `dense.${field}`);
    assert.deepEqual(Object.keys(row.methods).sort(), [...record.interactive_series_contract.methods].sort());
    for (const [method, value] of Object.entries(row.methods)) {
      for (const field of methodFields) finite(value[field], `${method}.${field}`);
    }
  }
  const compression = record.witnesses.find((w) => w.id === cubatureId);
  assert.ok(compression, 'the original-token cubature witness must exist');
  assert.equal(compression.shape.original_tokens, 64);
  assert.equal(compression.representative_count, 18);
  for (const field of ['selected_original_token_ids', 'selected_original_positions', 'selected_original_rope_angles', 'positive_weights']) {
    assert.equal(compression[field].length, compression.representative_count, `${field} must retain all representative metadata`);
    compression[field].forEach((value) => finite(value, field));
  }
  assert.equal(new Set(compression.selected_original_token_ids).size, compression.representative_count);
  assert.ok(compression.positive_weights.every((weight) => weight > 0));
  assert.equal(compression.anchor_records.length, compression.shape.anchors);
  for (const row of [...compression.anchor_records, ...compression.series]) {
    row.q.forEach((value) => finite(value, 'cubature query coordinate'));
    for (const field of ['relative_partition_error', 'abs_output_error_l2', 'directional_response_error_l2']) finite(row[field], field);
  }
  const harmonics = record.witnesses.find((w) => w.id === harmonicId);
  assert.ok(harmonics, 'the Bessel/Fejér witness must exist');
  assert.deepEqual(harmonics.methods.fourier_truncation.map((row) => row.M), harmonics.methods.fejer_positive_filter.map((row) => row.M));
  for (const rows of Object.values(harmonics.methods)) {
    for (const row of rows) {
      for (const field of ['M', 'Z', 'abs_output_error_l2', 'relative_partition_error', 'minimum_approximate_per_token_kernel', 'uniform_kernel_absolute_error_bound']) finite(row[field], field);
      row.o.forEach((value) => finite(value, 'harmonic output coordinate'));
    }
  }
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
    return [...html.matchAll(/<phase-recovery-evidence\b[^>]*>[\s\S]*?<\/phase-recovery-evidence>/g)].map((match) => ({ path, html: match[0] }));
  });
  assert.ok(matches.length > 0, 'Run the portal build with PhaseRecoveryEvidence mounted before running this build test.');
  return matches;
}

function assertNumberAttribute(actual, key, expected, label) {
  assert.ok(Object.hasOwn(actual, key), `${label}: missing ${key}`);
  assert.equal(Number(actual[key]), expected, `${label}: ${key} must match the recorded value`);
}

function assertMethodRowsMatch(panelHtml, row) {
  const rendered = [...panelHtml.matchAll(/<tr\b[^>]*data-method="[^"]+"[^>]*>/g)].map((match) => attributes(match[0]));
  assert.equal(rendered.length, data.interactive_series_contract.methods.length + 1);
  assert.equal(new Set(rendered.map((record) => record['data-method'])).size, rendered.length);
  for (const actual of rendered) {
    const key = actual['data-method'];
    const expected = key === 'dense' ? row.dense : row.methods[key];
    assert.ok(expected, `unknown displayed method ${key}`);
    for (const [attribute, field] of [['data-z', 'Z'], ['data-u', 'U'], ['data-o', 'o'], ['data-response', 'do_dq']]) {
      assertNumberAttribute(actual, attribute, expected[field], `${row.q}/${key}`);
    }
    if (key !== 'dense') {
      assertNumberAttribute(actual, 'data-abs-error', expected.abs_output_error, `${row.q}/${key}`);
      assertNumberAttribute(actual, 'data-partition-error', expected.relative_partition_error, `${row.q}/${key}`);
    }
  }
}

test('phase evidence has complete finite recorded data and original-token metadata', () => {
  assertReadableRecord(data);
});

test('phase evidence rejects missing queries, missing responses, and invalid representative weights', () => {
  const missingQuery = structuredClone(data);
  missingQuery.interactive_series.pop();
  assert.throws(() => assertReadableRecord(missingQuery));
  const missingResponse = structuredClone(data);
  delete missingResponse.interactive_series[0].methods.taylor2.do_dq;
  assert.throws(() => assertReadableRecord(missingResponse));
  const negativeWeight = structuredClone(data);
  negativeWeight.witnesses.find((w) => w.id === cubatureId).positive_weights[0] = -1;
  assert.throws(() => assertReadableRecord(negativeWeight));
});

test('built query panels and plotted samples match every saved query, method and response', () => {
  for (const { path, html } of renderedComponents()) {
    assert.equal(attributes(html)['data-source-sha256'], data.source_sha256, path);
    assert.match(html, /NumPy/);
    assert.match(html, /未使用 H3 或 Wan checkpoint/);
    assert.match(html, /不表示新增 query/);
    const panels = [...html.matchAll(/<div\b([^>]*data-query-panel[^>]*)>([\s\S]*?)<\/table>/g)];
    assert.equal(panels.length, data.interactive_series.length, path);
    assert.equal(panels.filter((panel) => !/\bhidden(?:=|\s|$)/.test(panel[1])).length, 1, 'one default query is readable without JavaScript');
    panels.forEach((panel, index) => {
      const actual = attributes(panel[1]);
      assertNumberAttribute(actual, 'data-query-index', index, path);
      assertNumberAttribute(actual, 'data-q', data.interactive_series[index].q, path);
      assertMethodRowsMatch(panel[2], data.interactive_series[index]);
    });
    const options = [...html.matchAll(/<option\b[^>]*value="(\d+)"[^>]*>/g)];
    assert.deepEqual(options.map((match) => Number(match[1])), data.interactive_series.map((_, index) => index));
    const curves = [...html.matchAll(/<polyline\b[^>]*data-chart-method="[^"]+"[^>]*>/g)].map((match) => attributes(match[0]));
    assert.deepEqual(curves.map((curve) => curve['data-chart-method']), ['dense', 'mean_pool', 'taylor2']);
    for (const curve of curves) {
      const key = curve['data-chart-method'];
      const expected = data.interactive_series.map((row) => key === 'dense' ? row.dense.o : row.methods[key].o);
      assert.deepEqual(JSON.parse(curve['data-recorded-values']), expected);
      assert.equal(curve.points.trim().split(/\s+/).length, expected.length, 'the chart must not invent intermediate samples');
    }
    // A stale/fabricated presentation value must fail the same parity check.
    assert.throws(() => assertMethodRowsMatch(panels[0][2].replace(/data-o="[^"]+"/, 'data-o="123456"'), data.interactive_series[0]));
  }
});

test('built cubature tables preserve actual original positions, weights and anchor/off-anchor errors', () => {
  for (const { html } of renderedComponents()) {
    for (const [attribute, expectedRows] of [['data-cubature-anchor', cubature.anchor_records], ['data-cubature-offset', cubature.series]]) {
      const rows = [...html.matchAll(new RegExp(`<tr\\b[^>]*${attribute}="[^\"]+"[^>]*>`, 'g'))].map((match) => attributes(match[0]));
      assert.equal(rows.length, expectedRows.length);
      rows.forEach((actual, index) => {
        const expected = expectedRows[index];
        assert.deepEqual(JSON.parse(actual['data-q']), expected.q);
        for (const [key, field] of [['data-output-error', 'abs_output_error_l2'], ['data-partition-error', 'relative_partition_error'], ['data-response-error', 'directional_response_error_l2']]) assertNumberAttribute(actual, key, expected[field], attribute);
        if (attribute === 'data-cubature-offset') assertNumberAttribute(actual, 'data-displacement', expected.query_displacement_norm, attribute);
      });
    }
    const representatives = [...html.matchAll(/<tr\b[^>]*data-representative-token="[^"]+"[^>]*>/g)].map((match) => attributes(match[0]));
    assert.equal(representatives.length, cubature.representative_count);
    representatives.forEach((actual, index) => {
      for (const [attribute, field] of [['data-representative-token', 'selected_original_token_ids'], ['data-position', 'selected_original_positions'], ['data-angle', 'selected_original_rope_angles'], ['data-weight', 'positive_weights']]) assertNumberAttribute(actual, attribute, cubature[field][index], 'representative');
    });
    assert.match(html, /动态 K\/V 变化后需要重建/);
  }
});

test('built harmonic table retains every Bessel/Fejér order and negative-kernel evidence', () => {
  for (const { html } of renderedComponents()) {
    const rows = [...html.matchAll(/<tr\b[^>]*data-harmonic-method="[^"]+"[^>]*>/g)].map((match) => attributes(match[0]));
    assert.equal(rows.length, Object.values(harmonic.methods).flat().length);
    for (const [method, expectedRows] of Object.entries(harmonic.methods)) {
      const actualRows = rows.filter((row) => row['data-harmonic-method'] === method);
      assert.equal(actualRows.length, expectedRows.length);
      actualRows.forEach((actual, index) => {
        const expected = expectedRows[index];
        for (const [attribute, field] of [['data-m', 'M'], ['data-z', 'Z'], ['data-output-error', 'abs_output_error_l2'], ['data-partition-error', 'relative_partition_error'], ['data-min-kernel', 'minimum_approximate_per_token_kernel'], ['data-kernel-bound', 'uniform_kernel_absolute_error_bound']]) assertNumberAttribute(actual, attribute, expected[field], method);
        assert.deepEqual(JSON.parse(actual['data-o']), expected.o);
      });
    }
    assert.ok(rows.some((row) => Number(row['data-min-kernel']) < 0), 'negative Fourier kernel values must remain visible in the evidence');
    assert.match(html, /共享同一个旋转前内容原型/);
    assert.match(html, /没有测量构造开销的摊销或 GPU 加速/);
  }
});
