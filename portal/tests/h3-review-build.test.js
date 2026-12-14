// Built HTML checks for the table-rendering defect found during this review.
// These checks do not replace browser layout or event testing.
import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync, existsSync} from 'node:fs';
import {fileURLToPath} from 'node:url';
import {resolve, dirname} from 'node:path';

const portal = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const topic = resolve(portal, 'dist/questions/multimodal-diffusion-blocks');

test('the five built H3 pages render tables and math rather than source delimiters', () => {
  for (const slug of ['', 'geometry', 'attention', 'hardware', 'timeline']) {
    const html = readFileSync(resolve(topic, slug, 'index.html'), 'utf8');
    assert.doesNotMatch(html, /<p>\|\s/, 'Unrendered Markdown table in ' + (slug || 'overview'));
    assert.doesNotMatch(html, /class="katex-error"/, 'Invalid mathematics in ' + (slug || 'overview'));
    for (const match of html.matchAll(/<script\b[^>]*\bsrc="(\/portal\/dist\/[^"]+)"/g)) {
      assert.ok(existsSync(resolve(portal, match[1].replace('/portal/', ''))), match[1]);
    }
  }
  const overview = readFileSync(resolve(topic, 'index.html'), 'utf8');
  assert.ok(/<th(?:\s[^>]*)?>阅读位置<\/th>/.test(overview), 'Render execution-stage table');
  assert.ok(/<th(?:\s[^>]*)?>介入的位置<\/th>/.test(overview), 'Render intervention table');
  const geometry = readFileSync(resolve(topic, 'geometry/index.html'), 'utf8');
  assert.ok(/<th(?:\s[^>]*)?>层次<\/th>/.test(geometry), 'Render geometry table');
  const attention = readFileSync(resolve(topic, 'attention/index.html'), 'utf8');
  assert.ok(/<th(?:\s[^>]*)?>Motion ↑<\/th>/.test(attention), 'Render author metrics table');
});

test('request preparation and layer work stay in separate built execution groups', () => {
  const html = readFileSync(resolve(topic, 'index.html'), 'utf8');
  assert.equal([...html.matchAll(/\bdata-step="/g)].length, 12);
  for (const id of ['inputs', 'patch', 'positions']) {
    assert.ok(html.indexOf('data-step="' + id + '"') < html.indexOf('class="hf-sample-loop"'));
  }
  for (const id of ['modulate', 'qkv', 'qknorm', 'rope', 'scores', 'joint_softmax', 'residual_ffn']) {
    assert.ok(html.indexOf('data-step="' + id + '"') > html.indexOf('class="hf-layer-loop"'));
  }
});
