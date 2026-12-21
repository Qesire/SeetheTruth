import test from 'node:test';
import assert from 'node:assert/strict';
import { executionTree, projectExecution } from '../src/lib/atlas-execution.js';
import { projectMathematics } from '../src/lib/atlas-projection.js';
import { drawFigure } from '../src/lib/atlas-figure.js';
import { instructions } from '../src/lib/atlas-instructions.js';
import { layerWeights } from '../src/lib/atlas-math.js';
import { moduleAddress } from '../src/lib/atlas-location.js';
import { stackMap, depthIndex } from '../src/lib/atlas-stack-map.js';

const models=['h3','wan'];
const contexts=m=>[[0,0],[1,1],[2,20],m==='h3'?[48,49]:[3,39]];
const count=(s,re)=>(s.match(re)||[]).length;
const wires=svg=>[...svg.matchAll(/data-read="([^"]+)" data-rail="([^"]+)"/g)]
  .map(([,id,rail])=>[id,...rail.split(' ').map(Number)]);

test('the overview partitions every event and distinguishes reads, positions and repeated bodies',()=>{
  for (const model of models) for (const [step,layer] of contexts(model)) {
    const tree=executionTree(model,step,layer), {clock,spec,records}=tree;
    const view=stackMap(tree), {nodes,rows,owner,links,bookmarks,svg}=view;
    assert.deepEqual(rows.flatMap(n=>n.members),tree.leaves.map(n=>n.id));
    assert.equal(owner.size,tree.leaves.length);
    assert.equal(rows.length,model==='wan'?9:8);
    for (const n of records.values()) assert.ok(view.locate(n)?.op,n.id);
    for (const n of nodes.values()) {
      const p=clock.at(n.index);
      assert.equal(p.id,n.op);
      assert.equal(n.tick,clock.tickAt(n.index));
      assert.equal(p.layer,n.layer);
      assert.equal(p.step,n.step);
      const address=moduleAddress(tree,view,n);
      assert.ok(address.area && address.context);
    }
    assert.equal(count(svg,/data-stack-depth=/g),1);
    assert.equal(count(svg,/data-stack-read=/g),rows.length-1);
    assert.equal(links.length,rows.length-1);
    assert.equal(count(svg,/data-leader=/g),bookmarks.length);
    assert.equal(count(svg,/marker-end=/g),links.length);
    assert.doesNotMatch(svg,/data-leader="[^"]+"[^>]+marker-end|NaN|undefined/);
    for(const [i,{from,to,reads}] of links.entries()) {
      assert.equal(from,rows[i].id);
      assert.equal(to,rows[i+1].id);
      assert.ok(rows[i].y+rows[i].height<rows[i+1].y);
      const witnesses=rows[i+1].members.flatMap(id=>
        records.get(id).reads.filter(src=>rows[i].members.includes(src)).map(src=>[src,id]));
      assert.ok(witnesses.length>0);
      assert.deepEqual(reads,witnesses);
    }
    for(const b of bookmarks) {
      assert.ok(nodes.has(b.parent));
      assert.ok(b.calls.every(id=>records.has(id)));
      assert.equal(clock.indexOf(b.op,b.step,b.layer),b.index);
    }
    const points=[...nodes.values()];
    for(const n of points) for (const b of points) if(n.id!==b.id) {
      assert.ok(Math.abs(n.x-b.x)>=(n.width+b.width)/2+8 ||
        n.y>=b.y+b.height+8 || b.y>=n.y+n.height+8,n.id+'/'+b.id);
    }
    assert.equal(nodes.get('stack-first').index,clock.indexOf('residual',step,0));
    assert.equal(nodes.get('stack-last').index,clock.indexOf('afterFFN',step,spec.layers-1));
    assert.equal(nodes.get('stack-parameters').value,tree.floor.parameterScope);
    for(let i=0;i<spec.layers;i++) assert.equal(depthIndex(58+(i%10)*18,22*Math.floor(i/10),spec.layers),i);
    const printed=stackMap(tree,{interactive:false,selected:'prob'}).svg;
    assert.doesNotMatch(printed,/tabindex|data-wire-hit|NaN|undefined/);
    assert.match(printed,/&quot;projection&quot;:&quot;stack&quot;/);
  }
});

test('exception bookmarks lead to specific occurrences in the pinned model, even at the last prediction',()=>{
  for (const model of models) for (const [step,layer] of contexts(model)) {
    const tree=executionTree(model,step,layer),view=stackMap(tree);
    const at=key=>view.nodes.get('stack-'+key);
    if (model==='h3') {
      assert.equal(at('take').op,'lang49');
      assert.equal(at('tail').op,'lang50');
      assert.equal(view.locate(tree.records.get('finalText')),at('tail'));
      assert.equal(view.locate(tree.records.get('condition')),at('take'));
      for (const [i,index] of [8,16,24].entries()) {
        const n=at('tap'+i);
        assert.equal(n.op,'tap'+i);
        assert.equal(n.step,0);
        assert.equal(view.locate(tree.records.get('vision'+index)),n);
        assert.deepEqual(tree.records.get(n.op).reads,['lang'+i,'vision'+index,'tokens']);
        assert.equal(n.label,'视觉 '+(index+1)+' → 图文 '+(i+1));
      }
      assert.equal(at('pixels').step,48);
      assert.equal(at('sound').op,'amp0');
    } else {
      assert.equal(at('high').step,step<2?step:0);
      assert.equal(at('low').step,step>=2?step:2);
      assert.equal(view.locate(tree.records.get('clock')),at(step<2?'high':'low'));
      assert.equal(at('cross').op,'crossprob');
      assert.equal(at('pixels').step,3);
    }
  }
});

test('visual bookmarks, source steps and layer names agree on both ends of each injection',()=>{
  const t=executionTree('h3',2,20);
  const taps=[];
  for (const n of t.leaves.filter(n=>n.unit?.stack==='vision')) {
    const {index,row}=n.unit;
    const detail=instructions(t,n.id);
    const save=[...detail.nodes.values()].find(x=>x.label==='保存深层视觉特征');
    const tap=row.deepstackTarget;
    assert.equal(Boolean(save),Number.isInteger(tap));
    if(!save) continue;
    const receiver=t.records.get('lang'+tap);
    assert.equal(receiver.unit.row.deepstackInjection,index);
    for(const s of [save.detail,receiver.detail,t.records.get('tap'+tap).detail]) {
      assert.ok(s.includes('视觉第 '+(index+1)+' 层'));
      assert.ok(s.includes('图文第 '+(tap+1)+' 层'));
    }
    taps.push([index,tap]);
  }
  assert.deepEqual(taps,[[8,0],[16,1],[24,2]]);
});

test('a run preserves all external reads and can isolate an arbitrary inner layer',()=>{
  for (const model of models) {
    const t=executionTree(model,2,20),all=new Set(t.records.keys()),h=model==='h3';
    const selected=h?'lang32':'t518';
    const view=projectExecution(t,all,selected);
    assert.equal(view.pivot,selected);
    assert.deepEqual(view.nodes.get(selected).members,[selected]);
    const reads=t.leaves.flatMap(n=>n.reads.map(r=>[r,n.id]))
      .filter(([a,b])=>view.owner.get(a)!==view.owner.get(b)).map(pair=>pair.join('/')).sort();
    assert.deepEqual(view.links.flatMap(l=>l.reads).map(pair=>pair.join('/')).sort(),reads);
    for (const n of view.nodes.values()) if (n.run) {
      assert.equal(n.members.length,n.run.end-n.run.start+1);
      assert.equal(n.first,t.records.get(n.members[0]).first);
      assert.equal(n.last,t.records.get(n.members.at(-1)).last);
      assert.ok(!['vae','amp','decode'].includes(n.run.stack));
      for (const [i,id] of n.members.entries()) if (i) {
        const previous=n.members[i-1];
        assert.equal(t.records.get(id).reads[0],previous);
        assert.deepEqual(t.leaves.filter(k=>k.reads.includes(previous)).map(k=>k.id),[id]);
      }
    }
    const runs=[...view.nodes.values()].filter(n=>n.run);
    assert.ok(runs.length);
    if (h) {
      assert.ok(view.nodes.size<t.leaves.length*.45);
      for(const id of ['lang0','lang1','lang2','lang49','vision8','vision16','vision24'])
        assert.deepEqual(view.nodes.get(id).members,[id]);
      assert.deepEqual(view.nodes.get('lang3').run,{stack:'language',start:4,end:32});
      assert.deepEqual(view.nodes.get('lang33').run,{stack:'language',start:34,end:49});
      assert.ok(view.nodes.get('lang49').outputs.includes('condition'));
      assert.ok(!view.nodes.get('lang50').outputs.includes('condition'));
      assert.equal(view.nodes.get('decoder0').members.length,36);
      const transfer=projectExecution(t,all,'lang49','lang48');
      assert.deepEqual(transfer.nodes.get('lang3').run,{stack:'language',start:4,end:48});
      assert.deepEqual(transfer.nodes.get('lang48').members,['lang48']);
      assert.ok(transfer.links.some(edge=>edge.from==='lang48' && edge.to==='lang49'));
    } else {
      assert.deepEqual(view.nodes.get('t51').run,{stack:'t5',start:1,end:17});
      assert.deepEqual(view.nodes.get('t519').run,{stack:'t5',start:19,end:24});
      assert.equal(view.nodes.get('t50').unit.row.kind,'embedding');
      assert.equal(view.nodes.get('t525').members.length,1);
    }
  }
});

test('the source of a preview owns its address across layer, step and encoder boundaries',()=>{
  for(const model of models) {
    const t=executionTree(model,2,20);
    function address(id,key) {
      const v=instructions(t,id);
      return moduleAddress(t,v,v.nodes.get(key));
    }
    assert.deepEqual(address('residual','input0'),{context:'预测 3',area:'主干第 20 层 · 前馈与残差'});
    assert.equal(address('q','input0').area,model==='h3'?'主干第 21 层 · 联合注意力':'主干第 21 层 · 自注意力');
    if(model==='h3') {
      assert.equal(address('q','input1').area,'主干入口 · 旋转表');
      assert.deepEqual(address('lang49','input0'),{context:'请求准备',area:'图文编码 · 第 49 层'});
      assert.equal(address('video','input1').context,'请求准备');
      const source=instructions(t,'video');
      for(const origin of ['nextV','nextA']) {
        const input=[...source.nodes.values()].find(n=>n.point?.id===origin);
        assert.equal(moduleAddress(t,source,input).context,'预测 2');
      }
    }
    for(const v of [projectExecution(t),projectExecution(t,new Set(t.records.keys()),'q'),projectMathematics(t)]) {
      for(const n of v.nodes.values()) {
        const {area,context}=moduleAddress(t,v,n);
        assert.ok(area && context);
        assert.doesNotMatch(area+context,/undefined|NaN/);
      }
    }
  }
});

test('a vertical trunk uses clear interior channels without touching unrelated bubbles',()=>{
  for (const model of models) for(const small of [false,true]) {
    const t=executionTree(model,2,20);
    for (const v of [projectExecution(t,new Set(['attention']),'q'),
      projectExecution(t,new Set(t.records.keys()),'q'),projectMathematics(t)]) {
      const svg=drawFigure(t,v,{small});
      const w=Number(/width="(\d+)"/.exec(svg)[1]);
      const inner=new Set();
      for (const [id,x,a,b] of wires(svg)) {
        assert.ok(x>=92+20 && x<=w-20 && a<b,id);
        for (const row of v.rows) {
          const live=row.filter(n=>a<n.y+n.height && b>n.y);
          for(const n of live) assert.ok(Math.abs(x-n.x)>=n.width/2+8-1e-6,id+' / '+n.id);
          if(live.some(n=>n.x<x) && live.some(n=>n.x>x)) inner.add(id);
        }
      }
      if (!v.kind && !v.nodes.has('norm2')) {
        assert.ok(inner.has('residual/afterSelf'));
        assert.ok([...inner].some(k=>k.startsWith('params/')));
      }
    }
  }
});

test('all five layers crossfade with a single semantic focus',()=>{
  const levels=['stack','continuity','math','ops','source'];
  for (const [i,z] of [.2,.38,.62,1,1.54].entries()) {
    assert.equal(layerWeights(z).level,levels[i]);
    assert.equal(layerWeights(z)[levels[i]],1);
  }
  for (let n=200;n<=2000;n++) {
    const w=layerWeights(n/1000);
    assert.ok(Math.abs(1-levels.reduce((sum,k)=>sum+w[k],0))<1e-9);
    assert.ok(levels.every(k=>w[k]>=0 && w[k]<=1));
    assert.ok(levels.filter(k=>w[k]>0).length<=2);
  }
});
