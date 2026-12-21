import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { readFileSync, mkdtempSync, mkdirSync, cpSync, copyFileSync, appendFileSync, rmSync } from 'node:fs';
import { dirname, resolve, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { tmpdir } from 'node:os';

const portal = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const require = createRequire(import.meta.url);
const { buildResearchTree, validate, resolveRepositoryLink } = require(join(portal, 'scripts/build-research-tree.cjs'));
const tree = JSON.parse(readFileSync(join(portal, 'knowledge/research-tree.json'), 'utf8'));
const seed = JSON.parse(readFileSync(join(portal, 'knowledge/seed.json'), 'utf8'));
const nodes = tree.trees.flatMap((entry) => [...entry.stages.flatMap((stage) => stage.nodes), ...entry.extra]).concat(tree.band.shared);
const byFile = new Map(nodes.map((node) => [node.file, node]));
const stages = ['encode', 'entry', 'attention', 'write', 'loop', 'decode'];
const commit = 'd8cd237a5157d7c4b5b74d5e9c43af4b14424271';

test('both models align the same six mechanisms without repeating a lecture', () => {
  assert.deepEqual(tree.trees.map((entry) => entry.id), ['wan', 'h3']);
  for (const entry of tree.trees) assert.deepEqual(entry.stages.map((stage) => stage.stageKey), stages);
  assert.equal(nodes.length, 40);
  assert.equal(byFile.size, nodes.length);
  assert.equal(nodes.filter((node) => node.file === '05G_H3_EXECUTION_MECHANISM_REVIEW.md').length, 1);
  assert.deepEqual(validate(tree, seed), []);
});

test('H3 conditional relay and receiver construction remain in the H3 tree', () => {
  for (const file of ['08D_CONDITIONAL_RELAY.md', '10_H3_CAUSAL_RECEIVER_SPARSITY.md', '10A_RECEIVER_ENERGY_AND_BLOCK_TRAINING.md', '10B_RECEIVER_METHOD_LITERATURE_BOUNDARY.md', '11_H3_METHOD_CORE_AND_MODAL_GEOMETRY.md']) {
    assert.equal(byFile.get(file).scope, 'h3', file);
    assert.equal(byFile.get(file).stageKey, 'write', file);
    assert.equal(tree.band.shared.some((node) => node.file === file), false);
  }
});

test('the complete-model topic connects both actual model guides', () => {
  const tower = tree.band.shared.find((node) => node.file === '07_WAN_H3_COMPLETE_TOWERS.md');
  assert.ok(tower);
  assert.deepEqual(tower.connections.map((edge) => edge.file), ['07A_WAN_WHOLE_MODEL.md', '07B_H3_WHOLE_MODEL.md']);
  for (const node of tree.band.shared) {
    assert.deepEqual(node.connections.map((edge) => edge.model), ['wan', 'h3']);
    for (const edge of node.connections) {
      assert.equal(byFile.get(edge.file).scope, edge.model);
      assert.ok(edge.reason.length > 10);
    }
  }
});

test('central comparisons have named, model-specific reading endpoints', () => {
  assert.deepEqual(tree.band.compare.map((row) => row.stageKey), stages);
  for (const row of tree.band.compare) {
    for (const model of ['wan', 'h3']) {
      assert.equal(byFile.get(row[model].file).scope, model);
      assert.equal(byFile.get(row[model].file).stageKey, row.stageKey);
      assert.ok(row[model].portalPath.startsWith('questions/'));
    }
  }
  const attention = tree.band.compare.find((row) => row.stageKey === 'attention');
  assert.equal(attention.wan.file, '05_CROSS_ATTENTION.md');
  assert.equal(attention.h3.file, '05B_H3_SINGLE_STREAM.md');
});

test('H3 geometry and sparse derivations open existing portal detail pages', () => {
  assert.equal(byFile.get('05G_H3_EXECUTION_MECHANISM_REVIEW.md').portalPath, 'questions/multimodal-diffusion-blocks/');
  assert.equal(byFile.get('05F_H3_NATIVE_GEOMETRY_AND_LAYOUT.md').portalPath, 'questions/multimodal-diffusion-blocks/geometry/');
  for (const file of ['05C_H3_SPARSE_ROPE_TRANSFER.md', '05D_H3_FUNCTIONAL_SPARSE_METHOD.md', '05E_H3_NATIVE_BORDER_COMPLETION.md']) {
    assert.equal(byFile.get(file).portalPath, 'questions/multimodal-diffusion-blocks/attention/');
  }
});

test('relative README links retain their repository directory', () => {
  const input = byFile.get('01_INPUT_BRANCHES.md');
  const config = input.external.find((link) => link.label === 'FFNDS 四步配置');
  assert.equal(config.sourcePath, 'tools/ffnds_fourstep/README.md');
  assert.equal(config.href, `https://github.com/Qesire/FFNDS/blob/${commit}/tools/ffnds_fourstep/README.md`);
  for (const node of nodes) assert.equal(node.internal.some((link) => link.file === 'README.md'), false);
  assert.deepEqual(resolveRepositoryLink('01_INPUT_BRANCHES.md', '../../tools/ffnds_fourstep/README.md#setup'), {
    repoPath: 'tools/ffnds_fourstep/README.md', fragment: '#setup',
  });
  assert.equal(resolveRepositoryLink('01_INPUT_BRANCHES.md', '../../../outside.md'), null);
  assert.equal(resolveRepositoryLink('01_INPUT_BRANCHES.md', 'https://example.com/README.md'), null);
});

test('all lesson identities are pinned to the reviewed FFNDS tree', () => {
  assert.equal(tree.source.commit, commit);
  assert.equal(tree.source.verifiedFiles, 85);
  assert.equal(byFile.get('07_WAN_H3_COMPLETE_TOWERS.md').source.blob, '7dca57d61b8d70cc1a4e402389574c446af5f422');
  assert.equal(byFile.get('10_H3_CAUSAL_RECEIVER_SPARSITY.md').source.blob, 'd1fe84500473f58a829c4f55ecf6151f43191938');
  assert.equal(byFile.get('11_H3_METHOD_CORE_AND_MODAL_GEOMETRY.md').source.blob, '964bec3c2365c21c1d4ad075165650bf7eea1603');
  for (const node of nodes) {
    assert.equal(node.source.commit, commit);
    assert.ok(node.href.includes(`/blob/${commit}/`));
    assert.ok(node.summary.length > 20);
  }
});

test('validation rejects a one-sided central topic', () => {
  const broken = structuredClone(tree);
  broken.band.shared[0].connections.pop();
  assert.ok(validate(broken, seed).some((message) => message.includes('两侧端点')));
});

test('validation rejects filename-driven model misclassification and false paths', () => {
  const broken = structuredClone(tree);
  const h3Write = broken.trees[1].stages.find((stage) => stage.stageKey === 'write');
  h3Write.nodes.find((node) => node.file === '10A_RECEIVER_ENERGY_AND_BLOCK_TRAINING.md').scope = 'shared';
  h3Write.nodes[0].portalPath = 'questions/multimodal-diffusion-blocks/missing/';
  const problems = validate(broken, seed);
  assert.ok(problems.some((message) => message.includes('模型归属')));
  assert.ok(problems.some((message) => message.includes('门户路径')));
});

test('validation rejects repeated source cards and unresolved internal references', () => {
  const broken = structuredClone(tree);
  broken.trees[0].stages[0].nodes.push(structuredClone(broken.trees[0].stages[0].nodes[0]));
  broken.trees[0].stages[0].nodes[0].internal.push({ file: 'README.md', title: 'wrong root', href: 'https://example.com/README.md' });
  const problems = validate(broken, seed);
  assert.ok(problems.some((message) => message.includes('讲义重复')));
  assert.ok(problems.some((message) => message.includes('关联讲义目标')));
});

test('a supplied FFNDS snapshot reproduces the atlas and rejects changed source bytes', { skip: !process.env.FFNDS_TREE }, () => {
  const dir = resolve(process.env.FFNDS_TREE);
  const fresh = buildResearchTree(dir, { sourceCommit: commit });
  const stable = (value) => ({ ...value, generatedAt: '', source: { ...value.source, verification: '' } });
  assert.deepEqual(stable(fresh), stable(tree));
  const scratch = mkdtempSync(join(tmpdir(), 'ffnds-tree-proof-'));
  try {
    const source = join(scratch, 'research', 'learning_tree');
    mkdirSync(dirname(source), { recursive: true });
    cpSync(dir, source, { recursive: true });
    copyFileSync(resolve(dir, '..', '..', 'source-manifest.json'), join(scratch, 'source-manifest.json'));
    appendFileSync(join(source, '01_INPUT_BRANCHES.md'), '\nChanged after snapshot.\n');
    assert.throws(() => buildResearchTree(source, { sourceCommit: commit }), /源文件与固定提交不一致：01_INPUT_BRANCHES\.md/);
  } finally {
    rmSync(scratch, { recursive: true, force: true });
  }
});
