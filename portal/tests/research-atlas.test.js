import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { readFileSync, existsSync } from 'node:fs';
import { dirname, resolve, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { buildResearchAtlas } from '../src/lib/research-atlas.js';
import { samplePath } from '../src/lib/atlas-path.js';
import { knowledgeGraph, toGexf } from '../src/lib/knowledge-gexf.js';

const portal = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const require = createRequire(import.meta.url);
const tree = JSON.parse(readFileSync(join(portal, 'knowledge/research-tree.json'), 'utf8'));
const catalog = require(join(portal, 'scripts/build.cjs')).buildCatalog();
const byId = new Map(catalog.questions.map((item) => [item.id, { ...item, group: 'questions', slug: item.id.split(':')[1] }]));
const portalPath = (path) => `/portal/${path}`;
const itemPath = (item) => portalPath(`${item.group}/${item.slug}/`);
const options = { byId, portalPath, itemPath, relations: catalog.relations };
const atlas = buildResearchAtlas(tree, options);
const graphById = new Map(atlas.nodes.map((node) => [node.id, node]));
const sourceRecords = [
  ...tree.trees.flatMap((model) => [...model.stages.flatMap((stage) => stage.nodes), ...(model.extra || [])]),
  ...tree.band.shared,
];
const sourceByFile = new Map(sourceRecords.map((record) => [record.file, record]));
const phases = ['encode', 'entry', 'attention', 'write', 'loop', 'decode'];
const hasSource = (node, record) => node.sources?.some((source) => source.href === record.href);

test('note anchors sample arc length across line and cubic boundaries', () => {
  const line = samplePath([['M', 0, 0], ['C', 0, 0, 0, 0, 120, 0], ['L', 120, 120]]);
  assert.equal(line.length, 21);
  for (const [i, point] of line.entries()) {
    assert.ok(Math.abs(point.x - Math.min(i * 12, 120)) < 1e-6);
    assert.ok(Math.abs(point.y - Math.max(i * 12 - 120, 0)) < 1e-6);
  }
  const bend = samplePath([['M', 0, 0], ['C', 0, 100, 100, 100, 100, 0]]);
  assert.ok(bend.some(({ x, y }) => Math.abs(x - 50) <= 6 && Math.abs(y - 75) < 1));
  assert.deepEqual(samplePath([['M', 2, 3], ['L', 2, 3]]), [{ x: 2, y: 3 }]);
  assert.throws(() => samplePath([['M', 0, 0], ['Q', 1, 1, 5, 5]]), /Unsupported/);
});

test('knowledge export separates lecture links from typed assertions and preserves evidence', () => {
  const items = ['papers', 'concepts', 'mechanisms', 'experiments', 'instruments', 'questions'].flatMap(group => catalog[group]);
  const graph = knowledgeGraph(tree, items, catalog.relations, (item) => item.id);
  const lectures = graph.nodes.filter(n => n.attributes.category === 'lecture');
  assert.equal(lectures.length, sourceByFile.size);
  for (const record of sourceByFile.values()) {
    const links = graph.edges.filter(e => e.source === 'lecture:' + record.file && e.label === 'links_to');
    assert.equal(links.length, new Set(record.internal.map(link => link.file)).size);
    for (const link of record.internal) {
      assert.ok(links.some(e => e.target === 'lecture:' + link.file && e.attributes.reason.includes(link.title)));
    }
  }
  for (const r of catalog.relations) {
    const edge = graph.edges.find(e => e.source === r.from && e.target === r.to && e.label === r.type);
    assert.equal(edge.attributes.scope, r.scope);
    assert.equal(edge.attributes.reason, r.reason);
    assert.equal(edge.attributes.sources, r.sources.join(' '));
  }
  assert.equal(graph.edges.filter(e => e.label === 'comparison').length, tree.band.compare.length * 2);
  assert.throws(() => knowledgeGraph(tree, items, [{ from: 'missing', to: items[0].id }], () => ''), /Unknown knowledge endpoint/);
  assert.match(toGexf({ nodes: [{ id: 'a', label: 'A & "B" <C>', attributes: {} }], edges: [] }), /A &amp; &quot;B&quot; &lt;C&gt;/);
});

test('every reviewed source is reachable from a model root, including shared research', () => {
  // Count the actual reviewed files, rather than accepting a display counter.
  assert.equal(sourceByFile.size, 40);
  const roots = atlas.nodes.filter((node) => node.kind === 'model');
  assert.deepEqual(roots.map((node) => node.model).sort(), ['h3', 'wan']);
  const reached = new Set(roots.map((node) => node.id));
  const queue = [...reached];
  for (const id of queue) {
    for (const edge of atlas.edges.filter((edge) => edge.source === id)) {
      assert.ok(graphById.has(edge.target), `Missing graph endpoint: ${edge.target}`);
      if (!reached.has(edge.target)) {
        reached.add(edge.target);
        queue.push(edge.target);
      }
    }
  }
  assert.equal(reached.size, atlas.nodes.length, 'Every graph card has a reading path');
  const reachableSources = new Set(atlas.nodes.filter((node) => reached.has(node.id)).flatMap((node) => node.sources || []).map((source) => source.href));
  for (const record of sourceRecords) assert.ok(reachableSources.has(record.href), `Unreachable source: ${record.file}`);
  assert.equal(atlas.counts.sources, sourceByFile.size);
});

test('source cards keep their reviewed model and mechanism when grouped into portal topics', () => {
  for (const model of ['wan', 'h3']) {
    const stages = atlas.nodes.filter((node) => node.kind === 'stage' && node.model === model);
    assert.deepEqual(stages.map((node) => node.stageKey), phases);
  }
  for (const record of sourceRecords) {
    const kind = record.scope === 'shared' ? 'shared' : 'topic';
    const owners = atlas.nodes.filter((node) => node.kind === kind && hasSource(node, record));
    assert.equal(owners.length, 1, `One primary reading card must expose ${record.file}`);
    assert.equal(owners[0].model, record.scope, record.file);
    assert.equal(owners[0].stageKey, record.stageKey, record.file);
    if (record.scope !== 'shared') {
      const parent = graphById.get(owners[0].parentId);
      assert.equal(parent.kind, 'stage', record.file);
      assert.equal(parent.model, record.scope, record.file);
      assert.equal(parent.stageKey, record.stageKey, record.file);
    }
  }
  // These files previously slipped into a common band through filename rules.
  for (const file of ['08D_CONDITIONAL_RELAY.md', '10A_RECEIVER_ENERGY_AND_BLOCK_TRAINING.md', '10B_RECEIVER_METHOD_LITERATURE_BOUNDARY.md', '11_H3_METHOD_CORE_AND_MODAL_GEOMETRY.md']) {
    const card = atlas.nodes.find((node) => node.kind === 'topic' && hasSource(node, sourceByFile.get(file)));
    assert.equal(card.model, 'h3', file);
    assert.equal(card.stageKey, 'write', file);
  }
});

test('each common question connects the corresponding Wan and H3 mechanisms with source reasons', () => {
  const shared = atlas.nodes.filter((node) => node.kind === 'shared');
  assert.deepEqual(shared.map((node) => node.stageKey), phases);
  for (const node of shared) {
    const comparison = tree.band.compare.find((row) => row.stageKey === node.stageKey);
    assert.ok(comparison);
    assert.equal(node.title, comparison.question);
    assert.equal(node.summary, comparison.summary);
    const bridges = atlas.edges.filter((edge) => edge.type === 'bridge' && edge.target === node.id);
    assert.equal(bridges.length, 2, node.id);
    assert.deepEqual(bridges.map((edge) => graphById.get(edge.source).model).sort(), ['h3', 'wan']);
    for (const edge of bridges) {
      const source = graphById.get(edge.source);
      const endpoint = comparison[source.model];
      assert.equal(source.kind, 'stage');
      assert.equal(source.stageKey, node.stageKey, 'A comparison cannot silently jump to another execution site');
      assert.equal(sourceByFile.get(endpoint.file).scope, source.model);
      assert.equal(sourceByFile.get(endpoint.file).stageKey, node.stageKey);
      assert.equal(edge.reason, endpoint.text, 'The graph must use the reviewed model-specific explanation');
      assert.ok(hasSource(node, sourceByFile.get(endpoint.file)), endpoint.file);
    }
  }
  const attention = tree.band.compare.find((row) => row.stageKey === 'attention');
  assert.equal(attention.wan.file, '05_CROSS_ATTENTION.md');
  assert.equal(attention.h3.file, '05B_H3_SINGLE_STREAM.md');
});

test('stage summaries and conceptual prerequisites retain their source and relation type', () => {
  for (const model of tree.trees) for (const stage of model.stages) {
    const rendered = atlas.nodes.find((node) => node.kind === 'stage' && node.model === model.id && node.stageKey === stage.stageKey);
    assert.equal(rendered.title, stage.title);
    assert.equal(rendered.summary, stage.detail);
    assert.equal(rendered.detail, stage.detail);
  }
  for (const edge of atlas.edges.filter((edge) => edge.type === 'dependency')) {
    const from = graphById.get(edge.source);
    const to = graphById.get(edge.target);
    assert.equal(from.model, to.model, 'A reading prerequisite must not turn a comparison into a causal crossing');
    assert.ok(catalog.relations.some((relation) => relation.type === 'requires' && relation.from === from.portal && relation.to === to.portal && relation.reason === edge.reason));
  }
});

test('H3 receiver lectures stay on the internal reading route, with the new modality audit accessible', () => {
  const files = ['10_H3_CAUSAL_RECEIVER_SPARSITY.md', '10A_RECEIVER_ENERGY_AND_BLOCK_TRAINING.md', '10B_RECEIVER_METHOD_LITERATURE_BOUNDARY.md', '11_H3_METHOD_CORE_AND_MODAL_GEOMETRY.md'];
  const expected = '/portal/questions/h3-receiver-lookahead/';
  const item = byId.get('question:h3-receiver-lookahead');
  assert.ok(item, 'The dynamic page catalog must generate the receiver route');
  assert.equal(itemPath(item), expected);
  assert.ok(existsSync(join(portal, 'src/notes/h3-receiver-lookahead.mdx')));
  for (const file of files) {
    const record = sourceByFile.get(file);
    const topic = atlas.nodes.find((node) => node.kind === 'topic' && hasSource(node, record));
    assert.ok(topic, file);
    assert.equal(topic.model, 'h3', file);
    assert.equal(topic.stageKey, 'write', file);
    assert.equal(topic.href, expected, file);
    assert.ok(topic.links.some((link) => link.href === expected), file);
  }
});

test('all source reading links resolve to catalog routes, checked-in detail pages, or fixed source files', () => {
  const sourceHrefs = new Set(sourceRecords.map((record) => record.href));
  const dynamicRoutes = new Set([...byId.values()].map(itemPath));
  for (const node of atlas.nodes) for (const link of node.links || []) {
    if (link.href.startsWith('/portal/')) {
      const path = link.href.slice('/portal/'.length).replace(/\/$/, '');
      assert.ok(dynamicRoutes.has(link.href) || existsSync(join(portal, 'src/pages', `${path}.astro`)), `Unknown reading route: ${link.href}`);
    } else {
      assert.ok(sourceHrefs.has(link.href), `Unknown source fallback: ${link.href}`);
    }
  }
});

test('an absent model stage or central comparison cannot silently disappear from the atlas', () => {
  const missingStage = structuredClone(tree);
  missingStage.trees.find((model) => model.id === 'h3').stages = missingStage.trees.find((model) => model.id === 'h3').stages.filter((stage) => stage.stageKey !== 'entry');
  assert.throws(() => buildResearchAtlas(missingStage, options), /requires aligned stage h3-entry/);
  const missingComparison = structuredClone(tree);
  missingComparison.band.compare = missingComparison.band.compare.filter((row) => row.stageKey !== 'attention');
  assert.throws(() => buildResearchAtlas(missingComparison, options), /Missing verified comparison attention/);
});
