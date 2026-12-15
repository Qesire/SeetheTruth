import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { reader } from '../src/lib/wan-reach.js';
import { clocks, readScene, readShares } from '../src/lib/h3-behavior.js';

const core = createRequire(import.meta.url)('../../learning_experience_core.js');
const run = reader(core);
const all = Array(8).fill(true);
const rowC = all.map((_, i) => i === 2);
const none = Array(4).fill(false);
const second = [false,true,false,false];

test('Wan self: score support, global redistribution and gated writeback are distinct', () => {
  const base = run('self','video');
  assert.deepEqual(base.s, rowC.map(c => c ? all : rowC));
  assert.deepEqual(base.p, all.map(() => all));
  assert.deepEqual(base.out, all);
  assert.deepEqual(base.end, all);
  assert.deepEqual(run('self','gate'), {...base, end:rowC});
  const shifted = run('self','row');
  for (const flags of [shifted.s.flat(), shifted.p.flat(), shifted.out])
    assert.ok(flags.every(x => !x));
  assert.deepEqual(shifted.end, rowC);
});

test('Wan cross: move the edit across self-attention or edit the shared table', () => {
  for (const [action, q, text, out] of [
    ['local', rowC, none, rowC],
    ['video', all, none, all],
    ['text', all.map(() => false), second, all],
  ]) {
    assert.deepEqual(run('cross',action), {
      q, k:text, v:text, p:out.map(x => Array(4).fill(x)), out, end:out
    });
  }
});

test('H3 base grid: both schedules advance and share endpoints', () => {
  let previous=clocks(0);
  assert.deepEqual(previous, {video:0,audio:0,terminal:false});
  for (let i=1;i<49;i++) {
    const t=clocks(i);
    assert.ok(!t.terminal && t.video > previous.video && t.audio > previous.audio);
    assert.ok(t.video < t.audio && t.audio < 1);
    previous=t;
  }
  assert.deepEqual(clocks(49), {video:1,audio:1,terminal:true});
  for (const invalid of [-1,50,0.5]) assert.throws(() => clocks(invalid), RangeError);
});

test('H3 example: keeping every audio key still allows its share to change', () => {
  const audio = {};
  for (const [key, weights] of [
    ['original',[1,1,2,4]], ['text',[5,1,2,4]], ['prune',[1,1,2,2]]
  ]) {
    const row=readShares(core,key);
    const sum=weights.reduce((a,b) => a+b);
    assert.equal(row.length,weights.length);
    row.forEach((p,i) => assert.ok(Math.abs(p-weights[i]/sum)<1e-10));
    audio[key]=row[2];
  }
  assert.ok(audio.text<audio.original && audio.original<audio.prune);
});

test('H3 video-only pruning leaves the audio query intact, restoring shares still loses the lamp', () => {
  const [full,text,cut,restored]=['original','text','prune','restore'].map(key=>readScene(core,key));
  const close=(x,y)=>assert.ok(Math.abs(x-y)<1e-10);
  const lampFraction=scene=>scene.video[4]/scene.shares[3];
  full.audio.forEach((value,i)=>close(value,[1,1,1,4,3][i]/10));
  for (const scene of [text,cut,restored]) assert.deepEqual(scene.audio,full.audio);
  close(lampFraction(full),.5);
  close(lampFraction(text),lampFraction(full));
  close(cut.shares[2],full.shares[2]/(1-full.video[4]));
  close(lampFraction(cut),0);
  restored.shares.forEach((p,i)=>close(p,full.shares[i]));
  close(lampFraction(restored),lampFraction(cut));
  close(restored.video[3],full.video[3]+full.video[4]);
  assert.notDeepEqual(restored.video,full.video);
});
