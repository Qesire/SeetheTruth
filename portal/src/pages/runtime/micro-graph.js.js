import { readFile } from 'node:fs/promises';
import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import { build } from 'esbuild';

export async function GET() {
  const root = resolve('..');
  const require = createRequire(import.meta.url);
  const { entries } = require(resolve(root, 'installed_block_packs.js'));
  const cases = entries.map(({ module }) => {
    const path = JSON.stringify('./' + module);
    return `case ${path}: return require(${path});`;
  }).join('\n');

  const result = await build({
    stdin: {
      contents: `
        export { default as core } from './learning_experience_core.js';
        export { default as graphLayout } from './graph_layout.js';
        export { default as nd, wanVideoRoPE3DFrequency as wanFrequency } from './nd_tensor.js';
        export { default as snapshots } from './observation_snapshots.js';
        export { default as observationUI } from './unified_observation_ui.js';
        export { default as stateMicroscope } from './state_microscope_ui.js';
      `,
      resolveDir: root,
    },
    bundle: true,
    format: 'esm',
    platform: 'browser',
    minify: true,
    write: false,
    plugins: [{
      name: 'trusted-block-pack-imports',
      setup(bundle) {
        bundle.onLoad({ filter: /installed_block_packs\.js$/ }, async ({ path }) => {
          const original = await readFile(path, 'utf8');
          const loader = '?require:null';
          if (original.split(loader).length !== 2) throw Error('Trusted pack loader changed');
          // Make the canonical build-time entries statically resolvable by the browser bundle.
          const contents = original.replace(loader, `?(id)=>{ switch(id){ ${cases} } }:null`);
          return { contents, resolveDir: root, loader: 'js' };
        });
      },
    }],
  });
  return new Response(result.outputFiles[0].text, {
    headers: { 'Content-Type': 'text/javascript; charset=utf-8' },
  });
}
