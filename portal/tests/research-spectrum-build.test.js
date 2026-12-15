// Source and static-publication checks. These do not execute a browser or H3.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

const data = JSON.parse(readFileSync(new URL('../src/data/model-research-spectrum.json', import.meta.url), 'utf8'));
const page = slug => readFileSync(new URL('../dist/questions/' + slug + '/index.html', import.meta.url), 'utf8');

function validateGraph(value) {
  const ids = new Set(value.opportunities.map(x => x.id));
  assert.equal(ids.size, value.opportunities.length, 'opportunity identity is unique');
  const stages = new Set(value.stages.map(x => x.id));
  for (const item of value.opportunities) {
    assert.ok(stages.has(item.stage), 'stage resolves');
    assert.ok(item.sources.length && item.sources.every(u => u.startsWith('https://')), 'source is inspectable');
    for (const id of item.related) assert.ok(ids.has(id), 'related opportunity resolves');
    for (const field of ['reads','writes','lifetime','equivalence','discriminating','cost','evidence']) {
      assert.ok(typeof item[field] === 'string' && item[field].length > 0, 'causal contract includes ' + field);
    }
  }
}

test('every research branch retains its source, consumer, lifetime and validity contract', () => {
  validateGraph(data);
  const bad = structuredClone(data);
  bad.opportunities[0].related.push('unknown-future-claim');
  assert.throws(() => validateGraph(bad), /related opportunity resolves/);
});

test('compiled spectrum contains every source record and the three descriptive views', () => {
  const html = page('wan-h3-research-spectrum');
  for (const item of data.opportunities) assert.ok(html.includes('data-opportunity="' + item.id + '"'));
  assert.equal((html.match(/class="rs-life"/g) || []).length, data.lifetimes.length);
  for (const view of ['tree','lifetime','paths']) assert.ok(html.includes('data-panel="' + view + '"'));
  assert.ok(!html.includes('class="katex-error"'));
});

test('literature audit publishes rendered comparison tables and scoped primary sources', () => {
  const html = page('wan-h3-literature-audit');
  assert.ok((html.match(/<table/g) || []).length >= 4);
  for (const source of ['2612.14231v1','2612.16349v1','2610.29441v1','2606.15796v2','projected.py']) {
    assert.ok(html.includes(source), 'retain primary source ' + source);
  }
  assert.ok(!html.includes('class="katex-error"'));
});
