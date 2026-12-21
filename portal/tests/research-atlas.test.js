import test from 'node:test';
import './atlas-closures.cases.js';
import './atlas-stack-map.cases.js';
import './atlas-bloom.cases.js';
import './atlas-source.cases.js';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { readFileSync, existsSync } from 'node:fs';
import { dirname, resolve, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { buildResearchAtlas } from '../src/lib/research-atlas.js';
import { samplePath } from '../src/lib/atlas-path.js';
import { knowledgeGraph, toGexf } from '../src/lib/knowledge-gexf.js';
import { executionTree, projectExecution, paths } from '../src/lib/atlas-execution.js';
import { runExperiment } from '../src/lib/atlas-experiment.js';
import { drawFigure } from '../src/lib/atlas-figure.js';
import { lectureCommit } from '../src/lib/atlas-lectures.js';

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

test('every prediction and layer has a unique place, every folded dependency retains its witnesses', () => {
  for (const model of ['wan', 'h3']) {
    const { layers, calls } = paths[model];
    assert.throws(() => executionTree(model, calls), RangeError);
    assert.throws(() => executionTree(model, 0, layers), RangeError);
    for (const [step, layer] of [[0, 0], [1, 1], [2, 18], [calls - 1, layers - 1]]) {
      const tree = executionTree(model, step, layer);
      const copies = unit => tree.leaves.filter(n => n.jump?.unit === unit).map(n => n.jump.index);
      assert.deepEqual(copies('step'), Array.from({ length: calls }, (_, i) => i).filter(i => i !== step));
      assert.deepEqual(copies('layer'), Array.from({ length: layers }, (_, i) => i).filter(i => i !== layer));
      const groups = [...tree.records.values()].filter(n => n.group);
      const all = new Set(groups.map(n => n.id));
      for (const open of [new Set(), all, ...groups.map(n => new Set([...n.parents, n.id]))]) {
        const view = projectExecution(tree, open);
        const expected = tree.leaves.flatMap(n => n.reads.filter(i => view.owner.get(i) !== view.owner.get(n.id)).map(i => i + '/' + n.id));
        const actual = view.links.flatMap(link => {
          assert.ok(view.nodes.get(link.from).rank < view.nodes.get(link.to).rank);
          return link.reads.map(([a, b]) => {
            assert.equal(view.owner.get(a), link.from);
            assert.equal(view.owner.get(b), link.to);
            return a + '/' + b;
          });
        });
        assert.deepEqual(actual.sort(), expected.sort());
        assert.ok(view.rows.every(r => r.length > 0 && r.length <= 3));
        if (open === all) {
          assert.equal(view.nodes.size, tree.leaves.length);
          const svg = drawFigure(tree, view, { interactive: false });
          assert.doesNotMatch(svg, /NaN|Infinity|<script|tabindex=/);
          assert.equal(svg.match(/data-op=/g).length, tree.leaves.length);
          assert.equal(svg.match(/data-read=/g).length, view.links.length);
        }
      }
    }
  }
});

test('model-specific tensor dependencies, tapped conditions and terminal states', () => {
  assert.equal(tree.source.commit, lectureCommit);
  const wan = executionTree('wan', 2, 39);
  const h3 = executionTree('h3', 48, 49);
  const reads = (tree, id) => tree.records.get(id).reads;
  assert.match(wan.floor.parameterScope, /low_noise_model\.blocks\.39/);
  assert.deepEqual(reads(wan, 'qheads'), ['qnorm']);
  assert.deepEqual(reads(wan, 'crossk'), ['text']);
  assert.deepEqual(reads(wan, 'crossq'), ['ln3']);
  assert.deepEqual(reads(wan, 'afterCross'), ['crossout', 'afterSelf']);
  assert.deepEqual(reads(wan, 'afterFFN'), ['afterCross', 'ffgate']);
  assert.deepEqual(reads(wan, 'decode0'), ['step3']);
  assert.deepEqual(reads(h3, 'qnorm'), ['qheads']);
  assert.deepEqual(reads(h3, 'refNoise'), ['vae19']);
  assert.deepEqual(reads(h3, 'reference'), ['refNoise']);
  assert.deepEqual(reads(h3, 'targetV'), ['vout', 'position']);
  assert.ok(reads(h3, 'nextV').includes('targetV'));
  for (const graph of [wan, h3]) for (const n of graph.records.values()) {
    const [path, lines] = n.lecture.href.split('#');
    assert.ok(sourceRecords.some(r => r.href === path), path);
    assert.match(lines, /^L\d+-L\d+$/);
  }
  assert.deepEqual(reads(h3, 'condition'), ['lang49']);
  assert.deepEqual(reads(h3, 'finalText'), ['lang63']);
  // DeepStack also indexes the destination with the visual position mask.
  for (const [i, tap] of [8, 16, 24].entries()) assert.deepEqual(reads(h3, 'tap' + i), ['lang' + i, 'vision' + tap,'tokens']);
  assert.deepEqual(reads(h3, 'context'), ['prob', 'vheads']);
  assert.deepEqual(reads(h3, 'act'), ['up', 'silu']);
  assert.deepEqual(reads(h3, 'vhead'), ['scale']);
  assert.deepEqual(reads(h3, 'ahead'), ['scale']);
  assert.deepEqual(reads(h3, 'unpack'), ['nextV']);
  assert.deepEqual(reads(h3, 'mono'), ['nextA']);
  assert.deepEqual(reads(h3, 'delivery'), ['rgb','stereo','sampleRate']);
  assert.ok(!h3.records.has('cross'));
});

test('effective K/V length changes the partition sum even when the discarded values are zero',()=>{
  const core=require('../../learning_experience_core.js');
  const t=executionTree('wan');
  const view=projectExecution(t,new Set(['attention']));
  for(let m=1;m<=8;m++){
    const experiment=runExperiment(core,'wan','padding',m);
    assert.equal(experiment.shape.rows.length,8);
    for(const [i,row] of experiment.shape.rows.entries()){
      const mass=i%2?1:2;
      assert.equal(row.before,(m+1)/2);
      assert.ok(Math.abs(row.total-row.z-(8-m))<1e-10);
      assert.ok(Math.abs(row.share-(8-m)/(8-m+m*mass))<1e-10);
      assert.ok(Math.abs(row.after-row.before*(1-row.share))<1e-10);
      assert.equal(row.after,experiment.current.value.output[i][0]);
    }
    const figure=drawFigure(t,view,{experiment,interactive:false});
    assert.equal((figure.match(/data-cell="padding"/g)||[]).length,8*(8-m));
    assert.equal((figure.match(/data-cell="valid"/g)||[]).length,8*m);
    if (m===6) assert.deepEqual(experiment.shape.rows.slice(0,2).map(r=>r.after),[3,2.625]);
  }
  for (const invalid of [0,9,1.5,NaN]) assert.throws(()=>runExperiment(core,'wan','padding',invalid),RangeError);
  assert.throws(()=>runExperiment(core,'h3','padding'),RangeError);
});

test('teaching interventions obey attention, residual and joint normalization invariants', () => {
  const core = require('../../learning_experience_core.js');
  const run = id => runExperiment(core, 'wan', id);
  const row = run('row');
  const affected = result => result.shape.rows.map(r=>r.values.filter(v=>v>1e-12).length);
  assert.deepEqual(affected(row),[1,0,1,1,1]);
  assert.equal(row.trace, 115);
  assert.ok(row.probes.get('prob').max < 1e-12);
  assert.ok(Math.abs(row.probes.get('after_ffn').max - 1) < 1e-12);
  const text = run('text');
  assert.deepEqual(affected(text),[0,0,0,8,8]);
  assert.equal(text.probes.get('after_self').max, 0);
  assert.ok(text.probes.get('after_cross').max > 0);
  const rope = run('rope');
  assert.deepEqual(affected(rope),[0,0,8,8,8]);
  assert.equal(rope.probes.get('v_heads').max, 0);
  assert.ok(rope.probes.get('prob').max > 0);
  const gate = run('ffn');
  assert.deepEqual(affected(gate),[0,0,0,0,8]);
  const value = id => gate.current.session.trace.steps.find(s => s.id === id).values;
  assert.deepEqual(value('after_ffn'), value('after_cross'));
  assert.equal(gate.probes.get('ffn_down_bias').max, 0);
  const single = run('channel');
  assert.deepEqual(affected(single),[1,1,8,8,8]);
  for (const n of executionTree('wan').records.values()) {
    if (n.probe) assert.ok(single.probes.has(n.probe), n.id);
  }
  assert.ok(single.probes.get('prob').max > 0);
  const joint = runExperiment(core, 'h3', 'prune');
  for (const [point,expected] of [[joint.shape.before,[1/12,4/12,7/12]],[joint.shape.after,[1/8,4/8,3/8]]]) {
    assert.ok(point.p.every((v,i)=>Math.abs(v-expected[i])<1e-12));
    assert.ok(Math.abs(point.xy[0]-(84*expected[0]+17*expected[1]+151*expected[2]))<1e-10);
    assert.ok(Math.abs(point.xy[1]-(138-116*expected[0]))<1e-10);
  }
  assert.ok(Math.abs(joint.probes.get('prob').a - 4 / 12) < 1e-12);
  assert.ok(Math.abs(joint.probes.get('prob').b - 4 / 8) < 1e-12);
  assert.ok(Math.abs(joint.probes.get('context').a - 44 / 12) < 1e-12);
  assert.ok(Math.abs(joint.probes.get('context').b - 28 / 8) < 1e-12);
  assert.throws(() => runExperiment(core, 'h3', 'text'), RangeError);
});
