import tree from '../../knowledge/research-tree.json';
import { catalog, items, itemPath } from '../lib/catalog.js';
import { knowledgeGraph, toGexf } from '../lib/knowledge-gexf.js';

export function GET() {
  return new Response(toGexf(knowledgeGraph(tree, items, catalog.relations, itemPath)), {
    headers: { 'Content-Type': 'application/xml; charset=utf-8' },
  });
}
