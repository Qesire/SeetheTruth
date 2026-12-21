import tree from '../../../../knowledge/research-tree.json';
import { volumes, compileVolume } from '../../../lib/atlas-volumes.js';

// Only the requested book travels to the browser. Build and export use the
// same typeset fragments and line addresses, with no Markdown parser on page.
export function getStaticPaths() {
  return volumes(tree).map(book=>({ params:{ id:book.id }, props:{book} }));
}

export function GET({ props }) {
  return new Response(JSON.stringify(compileVolume(props.book,volumes(tree))), {
    headers: { 'Content-Type':'application/json; charset=utf-8' },
  });
}
