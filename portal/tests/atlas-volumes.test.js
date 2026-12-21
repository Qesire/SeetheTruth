import { test } from 'node:test';
import assert from 'node:assert/strict';
import { fileURLToPath } from 'node:url';
import { readFileSync } from 'node:fs';
import { compileVolume, volumes } from '../src/lib/atlas-volumes.js';
import { indexLessons } from '../src/lib/atlas-lessons.js';
import { cueList, lectureCues } from '../src/lib/atlas-cues.js';
import { createConcordance, stepAt } from '../src/lib/atlas-concordance.js';
import { actionText, instructionAction } from '../src/lib/atlas-actions.js';
import { instructions, siteOf } from '../src/lib/atlas-instructions.js';
import { stackMap } from '../src/lib/atlas-stack-map.js';
import { continuityWindow } from '../src/lib/atlas-continuity.js';
import { executionTree, paths, projectExecution } from '../src/lib/atlas-execution.js';
import { projectMathematics } from '../src/lib/atlas-projection.js';

const root = fileURLToPath(new URL('../', import.meta.url));
const tree = JSON.parse(readFileSync(new URL('../knowledge/research-tree.json', import.meta.url)));
const books = indexLessons(tree);
const docs = volumes(tree);
const pages = new Map(docs.map(b=>[b.id,compileVolume(b,docs,root)]));

test('the pinned texts and the structure proofs compile to complete addressable articles', () => {
  assert.equal(docs.filter(b=>b.essay).length,12);
  assert.equal(docs.filter(b=>b.blob).length,40);
  assert.deepEqual(new Set(pages.keys()),new Set(Object.keys(lectureCues)));
  let display=0, inline=0, relations=0, total=0;
  for(const {id,html,steps,headings,inline:i,display:d} of pages.values()) {
    const lines=steps.map(s=>s.line);
    assert.deepEqual([...html.matchAll(/ data-paragraph="(\d+)"/g)].map(x=>Number(x[1])),lines,id);
    assert.ok(headings.length && headings.every(h=>lines.includes(h.line)),id);
    assert.equal((html.match(/class="katex-mathml"/g)||[]).length,d+i,id);
    assert.doesNotMatch(html,/katex-error|<script|<iframe|\son(?:error|load|click)=|javascript:|language-mermaid/i,id);
    for(const [,to] of html.matchAll(/ data-volume-link="([^"]+)"/g)) assert.ok(pages.has(to),to);
    assert.equal(stepAt(steps,0),0);
    assert.equal(stepAt(steps,100000),steps.length-1);
    display+=d; inline+=i; total+=lines.length; relations+=(html.match(/class="ar-relations"/g)||[]).length;
  }
  assert.ok(total>=4100 && display>=399 && inline>=1532);
  assert.equal(relations,4);
});

test('cross references resolve inside the reading pane, including named sections',()=>{
  let count=0;
  for (const p of pages.values()) {
    for (const [,url,id] of p.html.matchAll(/<a href="([^"]+)"[^>]*data-volume-link="([^"]+)"/g)) {
      const name=decodeURIComponent(new URL(url).hash.slice(1));
      if(!name) continue;
      const other=pages.get(id);
      if (/^L\d+/.test(name)) {
        const line=Number(/^L(\d+)/.exec(name)[1]);
        assert.ok(line<=other.steps.at(-1).end,url);
      } else {
        assert.ok(other.headings.some(h=>h.slug===name),url);
      }
      count++;
    }
  }
  assert.ok(count>=26);
});

for (const model of ['wan','h3']) {
  const reader=createConcordance(books,model);
  const t=executionTree(model,1,2);
  test(model+' every editorial change of operation owns a visible passage and targets the active tree',()=>{
    for(const id of reader.catalog.keys()) {
      const text=pages.get(id), cues=cueList(id,model), bound=reader.bind(text);
      assert.equal(cues[0].start,1,id);
      for(const [i,cue] of cues.entries()) {
        const next=cues[i+1]?.start || Infinity;
        const anchor=bound.find(s=>s.line>=cue.start && s.line<next);
        assert.equal(anchor?.line,cue.start,id+' L'+cue.start);
        assert.equal(anchor?.op,cue.op,id+' L'+cue.start);
        assert.ok(t.records.has(cue.op),id+' '+cue.op);
      }
      for (const [i,s] of bound.entries()) {
        assert.equal(stepAt(bound,s.line),i);
        assert.ok(s.line<=s.end && t.records.has(s.op));
      }
    }
  });
  test(model+' reverse lookup includes collapsed ranges, encoders, decoders and repeated layers',()=>{
    for(const n of t.records.values()) {
      const {id,line,op}=reader.locate(n);
      assert.ok(reader.catalog.has(id),n.id);
      const bound=reader.bind(pages.get(id));
      assert.equal(bound[stepAt(bound,line)]?.op,op,n.id+' → '+id+' L'+line);
    }
  });
  test(model+' source variants, overview bookmarks and continuity lanes describe actions',()=>{
    const seen=new Set();
    for (const n of t.leaves) {
      const site=siteOf(t,n.id);
      if (!site || seen.has(site.key)) continue;
      seen.add(site.key);
      for (const variant of instructions(t,n.id).options) {
        for(const x of instructions(t,n.id,variant).nodes.values())
          assert.match(instructionAction(t,x),/^[^。\n]+。$/,x.label);
      }
    }
    assert.ok(seen.size>20);
    for (const {svg,nodes} of [stackMap(t),continuityWindow(t)]) {
      const labels=[...svg.matchAll(/<text data-action=""[^>]*>([^<]+)<\/text>/g)];
      assert.equal(labels.length,nodes.size);
      for(const m of labels) assert.match(m[1],/。$/);
    }
  });
  test(model+' SVG action sentences cover every execution and mathematical projection',()=>{
    for (const [step,layer] of [[0,0],[1,2],[paths[model].calls-1,paths[model].layers-1]]) {
      const x=executionTree(model,step,layer);
      const view=projectExecution(x,new Set([...x.records.values()].filter(n=>n.group).map(n=>n.id)),'prob');
      for(const n of [...x.records.values(),...view.nodes.values(),...projectMathematics(x).nodes.values()]) {
        assert.match(actionText(model,n),/^[^。!?！？\n]{4,19}。$/,n.id);
      }
    }
  });
}

test('follow each equation in a single aligned derivation and both directions in the joint read',()=>{
  const w=createConcordance(books,'wan'), h=createConcordance(books,'h3');
  const phases=w.bind(pages.get('07A_WAN_WHOLE_MODEL')).filter(s=>s.line>=21&&s.line<=35);
  assert.deepEqual(phases.map(s=>[s.line,s.op]),[
    [21,'conditioned'],[26,'afterSelf'],[29,'afterCross'],[32,'affine'],[35,'afterFFN'],
  ]);
  const id='05B_H3_SINGLE_STREAM', lines=h.bind(pages.get(id)), t=executionTree('h3',2,20);
  for (const [line,op] of [[43,'scores'],[51,'context'],[56,'prob'],[76,'gate']]) {
    assert.equal(lines[stepAt(lines,line)].op,op);
    assert.deepEqual(h.locate(t.records.get(op),id,line),{id,line,op});
  }
});
