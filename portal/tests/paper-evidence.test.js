import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { test } from 'node:test';
import { evidenceDigest, MAX_EVIDENCE_BYTES, PAPER_EVIDENCE_SCHEMA, readPaperEvidence } from '../src/lib/paper-evidence.js';

const require = createRequire(import.meta.url);
const core = require('../../learning_experience_core.js');
const snapshots = require('../../observation_snapshots.js');
const telemetry = require('../../telemetry_evidence.js');
const runtime = { core, snapshots };
const paperId = 'paper:paged-attention';

test('the local package preserves its paper and the original profiler evidence class', async () => {
  const record = telemetry.example();
  const { packet, view } = readPaperEvidence(runtime, record, paperId, 'tiny-profiling.json');
  assert.equal(packet.schema, PAPER_EVIDENCE_SCHEMA);
  assert.equal(packet.name, 'tiny-profiling');
  assert.equal(packet.paperId, paperId);
  assert.equal(view.kind, 'telemetry');
  assert.equal(view.synthetic, true);
  assert.equal(view.evidence, 'SYNTHETIC_TELEMETRY_DEMO');
  assert.deepEqual(packet.record, record);
  assert.deepEqual(readPaperEvidence(runtime, JSON.parse(JSON.stringify(packet)), paperId).packet, packet);
  assert.throws(() => readPaperEvidence(runtime, packet, 'paper:lora'), /另一篇论文/);
  const changed = structuredClone(record);
  changed.meta.measurement = 'FILE_DECLARED';
  assert.notEqual(await evidenceDigest(changed), await evidenceDigest(record));
  assert.equal(
    readPaperEvidence(runtime, changed, paperId, 'measurement.json').view.evidence,
    'IMPORTED_TELEMETRY_UNATTESTED',
  );
});

test('pinned state steps are restored through the original engine and reject corruption', () => {
  const original = core.executeLab('deepinfer_kv', 'replay', {
    config: { numBlocks: 7, blockSize: 4 },
    operations: [{ op: 'arrive', id: 'A', tokenLen: 8 }, { op: 'allocate', id: 'A' }],
  });
  const record = snapshots.at(core, snapshots.create(core, original), 'kv:2');
  const { view } = readPaperEvidence(runtime, record, paperId, 'kv-cache.json');
  assert.equal(view.kind, 'snapshot');
  assert.equal(view.step, 2);
  assert.deepEqual(view.state, original.stateTrace);
  assert.equal(view.sourceHref, 'deepinfer_kv_lifecycle_lab.html');
  const damaged = { ...record, checksum: 'fnv1a32:deadbeef:12' };
  assert.throws(() => readPaperEvidence(runtime, damaged, paperId, 'bad.json'), /differs from exported snapshot/);
  const empty = snapshots.create(core, core.executeLab('paper', 'online_attention', { q: [[1]], k: [[2]], v: [[3]], chunk: 1 }));
  assert.equal(readPaperEvidence(runtime, empty, paperId, 'tradeoff.json').view.state, null);
});

test('unknown or oversized records are rejected before persistence', () => {
  assert.throws(() => readPaperEvidence(runtime, [], paperId, 'data.json'), /JSON/);
  assert.throws(() => readPaperEvidence(runtime, { schema: 'torchlens-raw' }, paperId, 'trace.json'), /请选择 SeetheTruth/);
  const record = { blob: 'x'.repeat(MAX_EVIDENCE_BYTES) };
  assert.throws(() => readPaperEvidence(runtime, record, paperId, 'large.json'), /5 MB/);
});
