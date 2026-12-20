import assert from 'node:assert/strict';
import {test} from 'node:test';
import {
  sourceRevision, mechanismSteps, layoutSnapshot, attentionCases,
  executeAttentionCase, axisCouplingCounterexample,
} from '../src/lib/h3-execution-contract.js';

const close = (actual, expected, tolerance = 1e-12) =>
  assert.ok(Math.abs(actual - expected) <= tolerance, `${actual} differs from ${expected}`);
const byId = snapshot => new Map(snapshot.tokens.map(row => [row.id, row]));
const parts = tile => tile.composition.map(({label, count, indexMin, indexMax}) => [label, count, indexMin, indexMax]);

test('the teaching chain has twelve source-pinned stages and marks the proposed insertion', () => {
  assert.deepEqual(mechanismSteps.map(step => step.id), [
    'inputs', 'patch', 'positions', 'project', 'modulate', 'qkv',
    'qknorm', 'rope', 'scores', 'joint_softmax', 'residual_ffn', 'writeback',
  ]);
  for (const step of mechanismSteps) {
    for (const field of ['title', 'input', 'operation', 'output', 'invariant', 'clock', 'sourceLabel']) {
      assert.equal(typeof step[field], 'string');
      assert.ok(step[field].length > 0);
    }
    assert.ok(step.source.includes(sourceRevision));
  }
  assert.equal(mechanismSteps.find(step => step.id === 'scores').evidence, 'pinned-source-with-proposed-insertion');
  assert.deepEqual(mechanismSteps.filter(step => step.phase === 'request').map(step => step.id), ['inputs', 'patch', 'positions']);
  assert.deepEqual(mechanismSteps.filter(step => step.phase === 'step').map(step => step.id), ['project']);
  assert.equal(mechanismSteps.find(step => step.id === 'qknorm').phase, 'layer');
  assert.equal(mechanismSteps.at(-1).phase, 'sampler');
});

test('original row and position formulas distinguish context, channel, and nonuniform video time', () => {
  const snapshot = layoutSnapshot();
  const rows = byId(snapshot);
  assert.deepEqual(snapshot.counts, {context: 8, audioPerChannel: 100, audio: 200, video: 512, total: 720});
  assert.deepEqual(rows.get('C:7').originalPosition, [7, 0, 0]);
  assert.equal(rows.get('C:7').role, 'prompt_context');
  assert.deepEqual(rows.get('A:L:99').originalPosition, [107, 0, 0]);
  assert.deepEqual(rows.get('A:R:99').originalPosition, [107, 0, 28]);
  assert.equal(rows.get('A:L:99').originalIndex, 107);
  assert.equal(rows.get('A:R:99').originalIndex, 207);
  assert.deepEqual(rows.get('V:0:7:7').originalPosition, [8, 28, 28]);
  assert.equal(rows.get('V:7:7:7').originalIndex, 719);
  // Independently enumerate the pixel-time starts, rather than calling a
  // production coordinate helper: first cell spans one frame, next four span four.
  const pixelStarts = [0, 1, 5, 9, 13, 17, 18, 22];
  pixelStarts.forEach((frames, t) => {
    close(rows.get(`V:${t}:0:0`).originalPosition[0], 8 + frames * 5 / 3);
    close(rows.get(`V:${t}:0:0`).timeSeconds, frames / 24);
  });
  assert.notEqual(rows.get('V:6:0:0').originalPosition[0] - rows.get('V:5:0:0').originalPosition[0],
    rows.get('V:5:0:0').originalPosition[0] - rows.get('V:4:0:0').originalPosition[0]);
});

test('each layout is a bijection and carry preserves every original coordinate and token role', () => {
  for (const audioPerChannel of [100, 128]) {
    const baseline = byId(layoutSnapshot({audioPerChannel}));
    for (const layout of ['raster', 'cube', 'interleave']) {
      const snapshot = layoutSnapshot({layout, audioPerChannel});
      assert.deepEqual(snapshot.tokens.map(row => row.newIndex), Array.from({length: snapshot.counts.total}, (_, i) => i));
      assert.equal(new Set(snapshot.tokens.map(row => row.originalIndex)).size, snapshot.counts.total);
      assert.equal(new Set(snapshot.tokens.map(row => row.id)).size, snapshot.counts.total);
      for (const row of snapshot.tokens) {
        const original = baseline.get(row.id);
        assert.equal(row.originalIndex, original.originalIndex);
        assert.equal(row.role, original.role);
        assert.equal(row.modalityTag, original.modalityTag);
        assert.deepEqual(row.originalPosition, original.originalPosition);
        assert.deepEqual(row.usedPosition, original.originalPosition);
      }
      assert.equal(snapshot.positionCheck.changedCount, 0);
      assert.equal(snapshot.positionCheck.equivalent, true);
      assert.equal(snapshot.positionCheck.unitFrequencyPhaseError, 0);
    }
  }
});

test('64 consecutive video-local rows mean a frame in raster and a 4³ cube in cube order', () => {
  const raster = layoutSnapshot({layout: 'raster', selectedId: 'V:1:0:4'});
  const cube = layoutSnapshot({layout: 'cube', selectedId: 'V:1:0:4'});
  assert.equal(raster.selected.originalIndex, 276);
  assert.equal(cube.selected.originalIndex, 276);
  assert.equal(cube.selected.newIndex, 288);
  assert.deepEqual([...new Set(raster.videoTiles.local[0].rows.map(row => row.indices.t))], [0]);
  assert.equal(new Set(raster.videoTiles.local[0].rows.map(row => row.indices.h)).size, 8);
  assert.equal(new Set(raster.videoTiles.local[0].rows.map(row => row.indices.w)).size, 8);
  const cubeIds = new Set(cube.videoTiles.local[0].rows.map(row => row.id));
  const expectedIds = new Set();
  for (let t = 0; t < 4; t++) for (let h = 0; h < 4; h++) for (let w = 0; w < 4; w++) {
    expectedIds.add(`V:${t}:${h}:${w}`);
  }
  assert.deepEqual(cubeIds, expectedIds);
  // The joint sequence's 64-row boundary is offset from video-local cubes.
  assert.equal(cube.videoTiles.local[0].rows[0].newIndex, 208);
  assert.equal(cube.selectedTile.origin, 'joint-sequence');
  assert.equal(cube.selectedTile.start, 256);
  assert.equal(cube.selectedVideoTile.origin, 'video-local');
  assert.equal(cube.selectedVideoTile.start, 64);
});

test('U=100 exposes L36+R28 only when the tile origin is stated', () => {
  const snapshot = layoutSnapshot({audioPerChannel: 100});
  assert.equal(snapshot.audioTiles.local[1].origin, 'audio-local');
  assert.deepEqual(parts(snapshot.audioTiles.local[1]), [['L', 36, 64, 99], ['R', 28, 0, 27]]);
  assert.equal(snapshot.audioTiles.local[1].mixedChannels, true);
  assert.deepEqual(parts(snapshot.audioTiles.global[0]), [['C', 8, 0, 7], ['L', 56, 0, 55]]);
  assert.deepEqual(parts(snapshot.audioTiles.global[1]), [['L', 44, 56, 99], ['R', 20, 0, 19]]);
  assert.deepEqual(parts(snapshot.audioTiles.global.at(-1)), [['R', 16, 84, 99], ['V', 48, 0, 47]]);
  const channelTiles = snapshot.audioTiles.channelPure;
  assert.deepEqual(channelTiles.map(tile => [tile.channel, tile.count, tile.paddingRequired]), [
    ['L', 64, 0], ['L', 36, 28], ['R', 64, 0], ['R', 36, 28],
  ]);
  assert.ok(channelTiles.every(tile => !tile.mixedChannels && tile.origin === 'channel-local'));
});

test('U=128 aligns audio-local channel blocks while an 8-row prefix still splits a global block', () => {
  const snapshot = layoutSnapshot({audioPerChannel: 128});
  assert.ok(snapshot.audioTiles.local.every(tile => !tile.mixedChannels));
  assert.deepEqual(snapshot.audioTiles.local.map(tile => tile.composition[0].label), ['L', 'L', 'R', 'R']);
  const mixedGlobal = snapshot.audioTiles.global.find(tile => tile.mixedChannels);
  assert.equal(mixedGlobal.start, 128);
  assert.deepEqual(parts(mixedGlobal), [['L', 8, 120, 127], ['R', 56, 0, 55]]);
});

test('interleaved 64-row audio tiles cover 32 times per channel, rather than L64 plus R64', () => {
  const snapshot = layoutSnapshot({layout: 'interleave', audioPerChannel: 128, selectedId: 'A:R:63'});
  assert.deepEqual(parts(snapshot.audioTiles.local[0]), [['L', 32, 0, 31], ['R', 32, 0, 31]]);
  assert.deepEqual(snapshot.audioTiles.local[0].rows.slice(0, 4).map(row => row.id), ['A:L:0', 'A:R:0', 'A:L:1', 'A:R:1']);
  assert.equal(snapshot.selected.originalIndex, 199);
  assert.equal(snapshot.selected.newIndex, 135);
  assert.deepEqual(snapshot.selected.originalPosition, [71, 0, 28]);
  const rows = byId(snapshot);
  for (let u = 0; u < 128; u++) {
    assert.equal(rows.get(`A:R:${u}`).newIndex - rows.get(`A:L:${u}`).newIndex, 1);
    assert.equal(rows.get(`A:R:${u}`).originalPosition[0], rows.get(`A:L:${u}`).originalPosition[0]);
  }
  close(32 / 40, 0.8);
  close(64 / 40, 1.6);
  assert.equal(snapshot.audioTiles.channelPure[0].rows.length + snapshot.audioTiles.channelPure[2].rows.length, 128);
});

test('renumber is an explicit coordinate corruption, even when the physical permutation is valid', () => {
  const snapshot = layoutSnapshot({layout: 'interleave', positionPolicy: 'renumber', audioPerChannel: 100, selectedId: 'A:R:63'});
  assert.equal(snapshot.selected.originalIndex, 171);
  assert.equal(snapshot.selected.newIndex, 135);
  assert.deepEqual(snapshot.selected.originalPosition, [71, 0, 28]);
  assert.deepEqual(snapshot.selected.usedPosition, [135, 0, 0]);
  assert.deepEqual(snapshot.positionCheck.originalDelta, [71, 0, 28]);
  assert.deepEqual(snapshot.positionCheck.usedDelta, [135, 0, 0]);
  assert.equal(snapshot.positionCheck.equivalent, false);
  assert.ok(snapshot.positionCheck.unitFrequencyPhaseError > 0.1);
});

test('resetting both media clocks preserves audio/video relative time but changes context/media phase', () => {
  const snapshot = layoutSnapshot({positionPolicy: 'reset_modal', selectedId: 'A:L:0'});
  const rows = byId(snapshot);
  assert.deepEqual(rows.get('C:7').usedPosition, [7, 0, 0]);
  assert.deepEqual(rows.get('A:L:0').usedPosition, [0, 0, 0]);
  assert.deepEqual(rows.get('A:R:0').usedPosition, [0, 0, 28]);
  close(rows.get('V:3:0:0').usedPosition[0] - rows.get('A:L:3').usedPosition[0],
    rows.get('V:3:0:0').originalPosition[0] - rows.get('A:L:3').originalPosition[0]);
  assert.equal(snapshot.positionCheck.changedCount, 712);
  assert.equal(snapshot.positionCheck.relativeCoordinateError, 8);
  close(snapshot.positionCheck.unitFrequencyPhaseError, 2 * Math.abs(Math.sin(4)));
  assert.equal(snapshot.positionCheck.equivalent, false);
});

test('dense readout matches independent integer masses and their weighted values', () => {
  const result = executeAttentionCase({case: 'dense'});
  assert.equal(result.evidence, 'source-independent-arithmetic-witness');
  close(result.current.denominator, 12);
  close(result.current.output, 11 / 3);
  close(result.current.audioShare, 1 / 3);
  close(result.current.shares.context, 1 / 12);
  close(result.current.shares.video, 7 / 12);
  close(result.current.probabilityTotal, 1);
  [1, 2, 2, 3, 4].forEach((mass, i) => close(result.rows[i].currentProb, mass / 12));
  const recombined = result.current.groups.reduce((sum, group) => sum + group.share * group.conditionalOutput, 0);
  close(recombined, 11 / 3);
  assert.equal(result.scoreSummary, null);
});

test('pruning one video key changes retained audio probabilities through the joint denominator', () => {
  const result = executeAttentionCase({case: 'prune_video'});
  close(result.dense.denominator, 12);
  close(result.current.denominator, 8);
  close(result.dense.output, 11 / 3);
  close(result.current.output, 7 / 2);
  close(result.dense.audioShare, 1 / 3);
  close(result.current.audioShare, 1 / 2);
  assert.equal(result.delta.keptAudioEdges, 2);
  assert.equal(result.delta.keptVideoEdges, 1);
  for (const row of result.rows.filter(row => row.modality === 'audio')) {
    assert.equal(row.kept, true);
    close(row.denseProb, 1 / 6);
    close(row.currentProb, 1 / 4);
  }
  const deleted = result.rows.find(row => row.id === 'V:1');
  assert.equal(deleted.kept, false);
  assert.equal(deleted.currentProb, 0);
});

test('independent source softmax loses source mass and is deliberately not normalized joint attention', () => {
  const result = executeAttentionCase({case: 'drop_source_mass'});
  assert.equal(result.current.denominator, null);
  close(result.current.probabilityTotal, 3);
  close(result.current.output, 80 / 7);
  for (const modality of ['context', 'audio', 'video']) close(result.current.shares[modality], 1);
  assert.ok(Math.abs(result.current.output - result.dense.output) > 1);
  // Equal averaging repairs the sum of probabilities, but still fails to
  // restore the original source masses (1,4,7)/12.
  assert.ok(Math.abs(result.current.output / 3 - result.dense.output) > 0.1);
});

test('pooled block scores can reverse the true mass ordering, while fine attention keeps original keys', () => {
  const result = executeAttentionCase({case: 'pooled_score'});
  const [a, b] = result.scoreSummary.candidateBlocks;
  close(a.pooledLogit, 0);
  close(a.proxyMass, 2);
  close(a.trueMass, Math.exp(2) + Math.exp(-2));
  close(b.pooledLogit, 0.5);
  close(b.proxyMass, 2 * Math.exp(0.5));
  close(b.trueMass, b.proxyMass);
  assert.ok(a.proxyMass < b.proxyMass);
  assert.ok(a.trueMass > b.trueMass);
  assert.deepEqual(result.scoreSummary.selectedBlockIds, ['V:B']);
  assert.deepEqual(result.scoreSummary.exactBestBlockIds, ['V:A']);
  assert.equal(result.scoreSummary.fineAttentionUsesOriginalKeys, true);
  assert.deepEqual(result.rows.filter(row => row.kept && row.modality === 'video').map(row => row.id), ['V:B:0', 'V:B:1']);
  close(result.current.denominator, 5 + 2 * Math.exp(0.5));
  close(result.current.output, (34 + 8 * Math.exp(0.5)) / (5 + 2 * Math.exp(0.5)));
  // Scoring must not overwrite keys with a pooled representative.
  assert.deepEqual(result.rows.find(row => row.id === 'V:A:0').key, [2, 0]);
  assert.deepEqual(result.rows.find(row => row.id === 'V:A:1').key, [-2, 0]);
});

test('constant-RMS content and axis-wise RoPE still produce a nonseparable mixed difference', () => {
  const result = axisCouplingCounterexample();
  close(result.queryRms, 1);
  for (const row of result.rows) {
    close(row.rms, 1);
    close(row.logit, row.analyticLogit);
  }
  const expected = [[2, 1], [1.5, 0]];
  result.matrix.forEach((row, t) => row.forEach((value, x) => close(value, expected[t][x])));
  close(result.mixedDifference, -0.5);
  close(result.separableControl.mixedDifference, 0);
  // For a positive rank-one kernel, the cross product ratio would equal one.
  const ratio = Math.exp(result.matrix[1][1] + result.matrix[0][0] - result.matrix[1][0] - result.matrix[0][1]);
  close(ratio, Math.exp(-0.5));
  assert.ok(Math.abs(ratio - 1) > 0.3);
});

test('finite fixture controls reject unsupported inputs and do not share mutable execution rows', () => {
  for (const invalid of [
    {layout: 'fiber'}, {positionPolicy: 'automatic'}, {audioPerChannel: 64},
    {audioPerChannel: '100'}, {selectedId: 'V:8:0:0'}, {selectedId: 'A:L:100'},
  ]) assert.throws(() => layoutSnapshot(invalid), RangeError);
  assert.throws(() => executeAttentionCase({case: 'learned_router'}), RangeError);
  assert.equal(attentionCases.length, 4);
  const first = layoutSnapshot();
  first.selected.usedPosition[0] = -999;
  assert.notEqual(layoutSnapshot().selected.usedPosition[0], -999);
  const attention = executeAttentionCase();
  attention.rows[0].key[0] = -999;
  assert.equal(executeAttentionCase().rows[0].key[0], 0);
});
