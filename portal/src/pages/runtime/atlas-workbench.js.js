import { resolve } from 'node:path';
import { build } from 'esbuild';

// Make the executable diagram a single, independently retryable module.
// Otherwise a cached failure of any transitive import survives a new entry URL.
export async function GET() {
  const result = await build({
    entryPoints: [resolve('src/lib/atlas-workbench.js')],
    format: 'esm', platform: 'browser', bundle: true, minify: true, write: false, charset: 'utf8',
  });
  return new Response(result.outputFiles[0].text, {
    headers: { 'Content-Type': 'text/javascript; charset=utf-8' },
  });
}
