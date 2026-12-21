import katex from 'katex';
import { build } from 'esbuild';
import { typesetCheckpoints } from '../../lib/atlas-checkpoints.js';
import tree from '../../../knowledge/research-tree.json';
import { indexLessons } from '../../lib/atlas-lessons.js';

// Ship only the reviewed text and source anchors, not a second graph.
export async function GET() {
  const books = indexLessons(tree);
  for (const book of Object.values(books)) for (const page of book.pages) {
    if (page.formula) page.formula = katex.renderToString(page.formula, {displayMode:true, strict:'ignore', trust:false});
  }
  const result = await build({
    stdin: {
      resolveDir: process.cwd(),
      contents: `import { renderReading } from './src/lib/atlas-reading-view.js';
        import { describeMath } from './src/lib/atlas-checkpoints.js';
        const equations=${JSON.stringify(typesetCheckpoints(katex))};
        export const books = ${JSON.stringify(books)};
        export function show(host, options) {
          if(options.point) describeMath(host.previousElementSibling,options.model,options.point,equations);
          renderReading(host, books, options);
        }`,
    },
    format: 'esm', platform: 'browser', bundle: true, minify: true, write: false, charset: 'utf8',
  });
  return new Response(result.outputFiles[0].text, {
    headers: { 'Content-Type': 'text/javascript; charset=utf-8' },
  });
}
