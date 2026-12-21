import { build } from 'esbuild';
import tree from '../../../knowledge/research-tree.json';
import { indexLessons } from '../../lib/atlas-lessons.js';

// Ship only the reviewed text and source anchors, not a second graph.
export async function GET() {
  const result = await build({
    stdin: {
      resolveDir: process.cwd(),
      contents: `import { renderReading } from './src/lib/atlas-reading-view.js';
        const books = ${JSON.stringify(indexLessons(tree))};
        export const show = (host, options) => renderReading(host, books, options);`,
    },
    format: 'esm', platform: 'browser', bundle: true, minify: true, write: false, charset: 'utf8',
  });
  return new Response(result.outputFiles[0].text, {
    headers: { 'Content-Type': 'text/javascript; charset=utf-8' },
  });
}
