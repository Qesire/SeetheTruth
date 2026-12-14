// Static publication contracts, not browser interaction or model execution.
import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
const page = slug => readFileSync(new URL('../dist/questions/'+slug+'/index.html',import.meta.url),'utf8');

test('every model floor is present in each compiled story and overview', () => {
  for (const slug of ['wan-h3-tower','wan-model-tower','h3-model-tower']) {
    const html = page(slug);
    assert.equal([...html.matchAll(/data-floor="\d+"\s+data-floor-model="wan"/g)].length,40,slug);
    assert.equal([...html.matchAll(/data-floor="\d+"\s+data-floor-model="h3"/g)].length,50,slug);
    assert.doesNotMatch(html,/class="katex-error"|<p>\|\s/);
    assert.ok(html.includes('pinned-source-structure'));
  }
});

test('annexes retain the final layer and the conditioner readout boundary', () => {
  const h3=page('h3-model-tower'),wan=page('wan-model-tower');
  for (const path of ['visual.blocks.26','language_model.layers.49','language_model.layers.63','token_refiner.refiner_blocks.1','vae.decoder.transformer_blocks.35']) assert.ok(h3.includes(path),path);
  assert.ok(wan.includes('text_encoder.model.blocks.23'));
  assert.ok(h3.includes('hidden_states[50]'));
  assert.ok(h3.includes('block 21') && h3.includes('block 22'));
});
