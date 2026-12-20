// Imported by research-atlas.test.js. These checks run without the model
// repositories. check-atlas-sources.mjs additionally verifies pinned code.
import assert from 'node:assert/strict';
import test from 'node:test';
import { executionTree, paths, projectExecution } from '../src/lib/atlas-execution.js';
import { instructions, siteOf, historyHops, historyStep } from '../src/lib/atlas-instructions.js';
import { drawMicro } from '../src/lib/atlas-micro-figure.js';
import { drawFigure } from '../src/lib/atlas-figure.js';
import { renderInstruction } from '../src/lib/atlas-micro-panel.js';
import { outputPort, readPort, rows, heads } from '../src/lib/atlas-tensors.js';
import { comparePorts, alignmentFor } from '../src/lib/atlas-alignment.js';
import { drawAlignment } from '../src/lib/atlas-gauges.js';
import { fingerSize } from '../src/lib/atlas-routing.js';
import { valueLife, inputPoints } from '../src/lib/atlas-values.js';
import { retainedAt, retainedIn } from '../src/lib/atlas-retained.js';
import { lifeBand } from '../src/lib/atlas-lifespan.js';
import { sourceFiles, sourceMark } from '../src/lib/atlas-sources.js';
import { graphML } from '../scripts/export-atlas-graph.mjs';

const models=Object.keys(paths);
const body=v=>[...v.nodes.values()].filter(n=>!n.origin);
function step(v,name) {
  const n=body(v).find(n=>n.label===name);
  assert.ok(n,v.site.key+' missing '+name);
  return n;
}
const at=(v,id)=>v.nodes.get(v.finished.get(id));
const sorted=a=>[...a].sort();
const count=(s,re)=>(s.match(re)||[]).length;

test('GraphML exports real reads with their logical positions and typed sockets, never order-only links',()=>{
  const tree=executionTree('wan');
  const {clock}=tree;
  const xml=[...graphML('wan')].join('');
  assert.match(xml,/edgedefault="directed"/);
  assert.equal(count(xml,/<node /g),clock.total);
  const next=clock.indexOf('nextV',0,39)+1, concat=clock.indexOf('concat',1,0)+1;
  const link=(a,b)=>xml.includes(`source="v${a}" target="v${b}"`);
  assert.ok(link(next,concat));
  assert.ok(!link(clock.indexOf('qheads')+1,clock.indexOf('k')+1));
  const width=outputPort(tree,'q').width;
  assert.match(xml,new RegExp(`<data key="e_features">${width}</data>`));
  assert.ok(xml.includes('op=q&amp;level=source'));
  assert.equal(count(xml,/<edge /g),Array.from({length:clock.total},(_,i)=>
    inputPoints(tree,clock.at(i)).length).reduce((acc,n)=>acc+n,0));
  assert.throws(()=>graphML('wan',true).next());
  assert.throws(()=>graphML('other').next());
  for (const fused of [false,true]) {
    const part=graphML('h3',fused).next().value;
    assert.equal(part.includes('&amp;qkv=fused'),fused);
    assert.ok(part.includes('op=prompt&amp;level=source'));
  }
});

test('each request, core, side stack and decoder site is closed under local reads and returns its real parent operands',()=>{
  for (const model of models) {
    const {calls,layers}=paths[model];
    for(const [k,l] of [[0,0],[2,20],[calls-1,layers-1]]) {
      const t=executionTree(model,k,l);
      const visited=new Set(),covered=new Set();
      for(const raw of t.leaves) {
        const site=siteOf(t,raw.id);
        if (raw.jump) { assert.equal(site,null); continue; }
        if (visited.has(site.key)) continue;
        visited.add(site.key);
        const first=t.records.get(site.ids[0]).first;
        const expectedInputs=new Set(), readers=[];
        for (const [i,id] of site.ids.entries()) {
          assert.ok(!covered.has(id));
          covered.add(id);
          assert.equal(t.clock.at(first+i).id,id);
          const record=t.records.get(id);
          for(const from of record.reads) if (!site.ids.includes(from))
            expectedInputs.add(from+'@'+readPort(t,from,id).key);
          for (const g of valueLife(t,record).groups) if(!site.ids.includes(g.id))
            readers.push([id,g.id,g.first.index,g.last.index,g.count].join('/'));
        }
        const normal=instructions(t,raw.id);
        for(const variant of normal.options) {
          const v=variant==='normal'?normal:instructions(t,raw.id,variant);
          const name=[model,site.key,k,l,variant].join(' / ');
          assert.equal(v.variant,variant,name);
          assert.deepEqual(sorted(v.entries.keys()),sorted(expectedInputs),name);
          assert.deepEqual(sorted(v.finished.keys()),sorted(site.ids),name);
          // Entering from the previous/next call has to land on the
          // corresponding outer operation. Equal ticks include chunks and
          // projections that share one fused backend call.
          const owners=body(v).map(n=>site.ids.indexOf(n.results?.[0]||n.op));
          assert.equal(owners[0],0,name);
          const end=body(v).at(-1);
          assert.ok(end.op===site.ids.at(-1)||end.results?.includes(site.ids.at(-1)),name);
          assert.ok(owners.every((v,i)=>!i||v>=owners[i-1]),name);
          const returns=site.ids.map(id=>at(v,id).tick);
          assert.ok(returns.every((v,i)=>!i||v>=returns[i-1]),name);
          const actual=[];
          const svg=drawMicro(t,v);
          assert.doesNotMatch(svg,/NaN|undefined|Infinity|\[object Object\]/,name);
          assert.equal(count(svg,/data-instruction="/g),v.nodes.size);
          assert.equal(count(svg,/data-contact="in"/g),v.links.length);
          const unit=Number(/data-tick-unit="(\d+)"/.exec(svg)[1]);
          const start=v.nodes.get('i0').y;
          for(const row of v.rows) {
            for(const [i,n] of row.entries()) {
              if(i>0) assert.ok(row[i-1].x+row[i-1].width/2 < n.x-n.width/2,name);
              if(n.origin) {
                assert.equal(n.tick,0);
                assert.ok(n.outputs.length && n.point && n.y<start,name);
                assert.ok(site.ids.some(id=>inputPoints(t,t.clock.at(t.records.get(id).first))
                  .some(p=>p.index===n.point.index)),name+' / '+n.origin);
              } else {
                assert.ok(n.ref.href.includes('#L'+n.ref.a),name);
                assert.equal(n.y,start+(n.tick-1)*unit,name);
                assert.ok(row.length===1 || n.kind==='split',name+' / '+n.id);
                assert.ok(n.outputs.length||n.results?.length||n.note||n.receivers?.length,name);
              }
              assert.equal(typeof n.value,'string');
              if (n.spec?.width!=null) assert.ok(Number.isSafeInteger(n.spec.width)&&n.spec.width>0,name);
              for(const id of n.results||[]) {
                const rawPort=outputPort(t,id);
                if(rawPort.kind!=='pairs') assert.equal(n.spec.width,rawPort.width,name+' / '+id);
                assert.equal(at(v,id),n);
              }
              for (const g of n.receivers||[]) actual.push([g.via,g.id,g.first.index,g.last.index,g.count].join('/'));
              const uses=n.outputs.map(id=>v.nodes.get(id));
              if(uses.length) {
                assert.equal(v.nodes.get(n.last).tick,Math.max(...uses.map(u=>u.tick)));
                assert.equal(v.nodes.get(n.first).tick,Math.min(...uses.map(u=>u.tick)));
              }
              for(const u of uses) {
                assert.ok(u.inputs.includes(n.id));
                assert.ok(n.tick<u.tick && n.y+n.height+14<u.y,name+' / '+n.id+' → '+u.id);
              }
            }
          }
          assert.deepEqual(sorted(actual),sorted(readers),name);
          if (k===0) {
            const previous=new Map([...v.nodes].map(([id,n])=>[id,n.y]));
            const compact=drawMicro(t,v,{small:true});
            const width=Number(/viewBox="0 0 (\d+) /.exec(compact)[1]);
            assert.equal(count(compact,/data-contact="in"/g),v.links.length);
            for(const row of v.rows) for(const [i,n] of row.entries()) {
              assert.equal(n.y,previous.get(n.id),name);
              assert.ok(n.x-n.width/2>=84 && n.x+n.width/2<=width,name);
              if(i) assert.ok(row[i-1].x+row[i-1].width/2<n.x-n.width/2,name);
            }
          }
        }
      }
      assert.deepEqual(sorted(covered),sorted(t.leaves.filter(n=>!n.jump).map(n=>n.id)));
    }
  }
});

test('Wan nested Q expressions precede K and V. H3 and fused SwiGLU siblings use their actual production time',()=>{
  const wan=executionTree('wan',1,1), h3=executionTree('h3',1,1);
  function order(tree,ids) {
    const v=instructions(tree,ids[0]);
    drawMicro(tree,v);
    for (const [i,id] of ids.entries()) if(i) assert.ok(at(v,id).y>at(v,ids[i-1]).y);
    return v;
  }
  const w=order(wan,['q','qnorm','qheads','k','knorm','kheads','v','vheads','qrope','krope']);
  assert.equal(at(w,'v').ref.a,140);
  assert.equal(at(w,'k').ref.a,139);
  assert.equal(step(w,'复数乘法').spec.width,2560);
  const ordinary=order(h3,['q','k','v','qheads','kheads','vheads','qnorm','knorm','qrope','krope']);
  assert.deepEqual(['q','k','v'].map(k=>at(ordinary,k).ref.a),[179,180,181]);
  const fused=executionTree('h3',1,1,{fused:true});
  const v=instructions(fused,'q');
  assert.equal(v.variant,'fused');
  const svg=drawMicro(fused,v,{interactive:false,selected:'i0'});
  const children=['q','k','v'].map(k=>at(v,k));
  const start=step(v,'联合投影');
  assert.ok(children.every(n=>n.tick===start.tick+1 && n.inputs[0]===start.id && n.y===children[0].y));
  assert.deepEqual(children.map(n=>n.lane),[-1,0,1]);
  const span=n=>fingerSize(n.spec,v.pinUnit).span;
  assert.equal(span(start),children.reduce((s,n)=>s+span(n),0));
  assert.deepEqual(children.map(n=>[n.slice.start,n.slice.end]),[[0,7168],[7168,14336],[14336,21504]]);
  for (const n of children) {
    const token='data-slice="'+n.slice.start+'/'+n.slice.end+'"';
    assert.equal(svg.split(token).length,3,'slice boundaries match on both sides');
  }
  assert.equal(count(svg,/data-use="/g),1);
  assert.ok(svg.includes('href="'+start.ref.href+'"'));
  assert.ok(svg.includes('data-lifespan='));
  const gauge=renderInstruction(fused,v,children[1]);
  assert.match(gauge,/data-gauge="split"/);
  assert.equal(count(gauge,/data-features="7168"/g),3);
  assert.match(gauge,/data-features="21504"/);
  for(const t of [h3,fused]) {
    const ff=instructions(t,'up');
    assert.equal(at(ff,'glu').tick,at(ff,'up').tick);
    assert.equal(at(ff,'up').last,at(ff,'act').id);
    assert.equal(at(ff,'glu').last,at(ff,'silu').id);
    const view=projectExecution(t,new Set(t.records.keys()));
    drawFigure(t,view);
    const q=view.nodes.get('q'),k=view.nodes.get('k'),v=view.nodes.get('v');
    if(t.fused) assert.ok(q.y===k.y && k.y===v.y);
    else assert.ok(q.y<k.y && k.y<v.y);
    assert.equal(view.nodes.get('up').y,view.nodes.get('glu').y);
  }
});

test('cross-chunk cache handoff preserves the convolution slot, width, Rep sentinel and causal read-before-write order',()=>{
  const t=executionTree('wan');
  for (const raw of t.leaves) {
    if (raw.jump) continue;
    const first=instructions(t,raw.id);
    if (!first.options.includes('later')) continue;
    const variants=first.options.map(mode=>instructions(t,raw.id,mode));
    for (const v of variants) {
      const writes=body(v).filter(n=>n.history==='write');
      const reads=body(v).filter(n=>n.history==='read');
      assert.equal(writes.length,raw.unit.row.kind==='residual'?2:1);
      assert.equal(reads.length,v.variant==='normal'?0:writes.length);
      for (const n of [...reads,...writes]) {
        if(n.history==='read') assert.ok(n.tick<writes[n.slot].tick);
        const hops=historyHops(v,n);
        assert.ok(hops.length);
        for(const hop of hops) {
          const dest=historyStep(variants.find(other=>other.variant===hop.variant),hop);
          assert.equal(dest.slot,n.slot);
          assert.notEqual(dest.history,n.history);
          assert.equal(dest.spec?.width,n.spec?.width);
        }
      }
    }
  }
  const v=instructions(t,'vae1','later');
  for (const [i,conv] of body(v).filter(n=>n.label==='因果三维卷积').entries()) {
    const slot=kind=>body(v).find(n=>n.history===kind&&n.slot===i);
    assert.ok(slot('read').tick<conv.tick && conv.tick<slot('write').tick);
    assert.ok(slot('write').tick<step(v,'合并旁路').tick);
  }
  for(const id of ['decode9','decode13']) {
    const labels=mode=>body(instructions(t,id,mode)).map(n=>n.label);
    assert.ok(!labels('normal').includes('时间卷积'));
    assert.ok(labels('next').includes('短片生成零帧')&&!labels('next').includes('接入旧槽'));
    assert.ok(labels('later').includes('接入旧槽')&&!labels('later').includes('短片生成零帧'));
  }
});

test('AMP branches reuse the same input but enter the Python loop in order and accumulate immediately',()=>{
  const t=executionTree('h3',3,20);
  for(let i=0;i<7;i++) {
    const v=instructions(t,'amp'+i);
    drawMicro(t,v);
    const x=step(v,'一维转置卷积');
    const starts=x.outputs.map(id=>v.nodes.get(id));
    const sums=body(v).filter(n=>n.ref.a===481);
    assert.deepEqual(starts.map(n=>n.lane),[-1,0,1]);
    assert.equal(sums.length,3);
    for(let j=0;j<3;j++) {
      assert.ok(starts[j].y<sums[j].y);
      if(j) {
        assert.ok(starts[j].y>sums[j-1].y);
        assert.ok(sums[j].inputs.includes(sums[j-1].id));
      }
    }
    const band=lifeBand(t,v,x);
    assert.ok(band.includes('data-last-y="'+(starts[2].y+starts[2].height/2)+'"'));
    assert.equal(count(band,/data-use=/g),3);
    assert.equal(step(v,'按分支数取平均').inputs[0],sums[2].id);
  }
});

test('the first scheduler lookup, later step index, final prediction, and visual/audio order remain distinct',()=>{
  const first=executionTree('h3'), late=executionTree('h3',48,49);
  for (const id of ['nextV','nextA']) {
    assert.ok(body(instructions(first,id)).some(n=>n.label==='初始化本路步号'));
    const v=instructions(late,id);
    assert.ok(!body(v).some(n=>n.label==='初始化本路步号'));
    assert.ok(step(v,'沿用本路步号').tick<step(v,'递增本路步号').tick);
    assert.ok(step(v,'加权旧目标').tick<step(v,'加权估计').tick);
    assert.equal(valueLife(late,late.records.get(id)).last.id,id==='nextV'?'unpack':'mono');
  }
  for(const [a,b] of [['vhead','vout'],['vout','ahead'],['nextV','nextA'],['unpack','mono'],['mono','videoIn'],['rgb','audioIn']])
    assert.ok(late.clock.indexOf(a)<late.clock.indexOf(b));
  for (let i=0;i<4;i++) {
    const v=instructions(executionTree('wan',i,39),'nextV');
    assert.equal(body(v).some(n=>n.label==='加回下一份噪声'),i<3);
  }
});

test('mask, position tables and retained visual states keep their own consumers across layers',()=>{
  for(const [model,counts] of [['wan',{tokenize:26,t5Lengths:1}],['h3',{visionMap:27,languageMap:64,videoAngles:36,vaeStats:2,condition:49}]]) {
    const t=executionTree(model,2,20);
    for(const [id,count] of Object.entries(counts)) {
      const life=valueLife(t,t.records.get(id));
      assert.equal(life.count,count);
      for(const g of life.groups) assert.ok(inputPoints(t,g.last).some(p=>p.index===life.birth.index));
    }
    const branches=model==='wan'?[['tokenize','t50'],['tokenize','t524']]:
      [['vision8','tap0'],['vision16','tap1'],['vision24','tap2'],['tokens','tap2'],['lang49','condition'],['vaeStats','vae19']];
    for(const [id,recipient] of branches) {
      const v=instructions(t,id);
      const senders=body(v).filter(n=>n.receivers?.some(g=>g.id===recipient));
      assert.equal(senders.length,1);
      assert.equal(senders[0].spec.key,readPort(t,id,recipient).key);
    }
    const attention=instructions(t,'prob');
    const kernel=at(attention,'prob');
    assert.equal(kernel.kind,'call');
    assert.equal(kernel,at(attention,'scores'));
    assert.equal(kernel,at(attention,'scaled'));
    assert.equal(kernel.spec.kind,'heads');
  }
});

test('fits use ordered axes, feature counts and real typed operands, including retained and folded values',()=>{
  const h=executionTree('h3',1,2), w=executionTree('wan',1,2);
  assert.equal(alignmentFor(h,'conditioned','q','residual').match.status,'same');
  assert.equal(alignmentFor(h,'conditioned','q','q').match.status,'width');
  assert.equal(alignmentFor(h,'q','qheads','qheads').match.status,'reshape');
  assert.equal(alignmentFor(w,'crossk','crossscores','qrope').match.status,'axes');
  assert.equal(comparePorts(heads('N',56),heads('N',112,64)).status,'axes');
  assert.equal(comparePorts(rows('R',96),rows('V',96)).status,'axes');
  assert.throws(()=>readPort(h,'conditioned','q',rows('N',7168)),/张量轴/);
  assert.throws(()=>readPort(h,'q','qheads',heads('N',56)),/张量轴/);
  assert.throws(()=>readPort(w,'crossk','crossscores',heads('N',40)),/张量轴/);
  assert.throws(()=>readPort(w,'crossv','crossscores'),/未声明/);
  assert.equal(readPort(h,'step0','video').width,96);
  assert.equal(readPort(h,'step0','audio').width,32);
  assert.equal(readPort(h,'vision8','tap0').width,5120);
  assert.equal(readPort(h,'vision8','vision9').width,1152);
  const teeth=id=>fingerSize(outputPort(w,id)).count;
  assert.equal(teeth('noise')+teeth('conditioning'),teeth('concat'));
  assert.equal(fingerSize(outputPort(h,'prob')).unit,null);
  for (const [t,name] of [[h,'params'],[w,'q'],[h,'lang49'],[h,'amp0']]) {
    const v=instructions(t,name);
    const svg=drawMicro(t,v);
    const units=new Set([...svg.matchAll(/data-pin-unit="(\d+)"/g)].map(m=>Number(m[1])));
    assert.deepEqual([...units],[v.pinUnit]);
    assert.ok(v.pinUnit>0);
  }
});

test('source anchors require pinned versions, exact file hashes and finite, ordered line intervals',()=>{
  for(const [id,f] of Object.entries(sourceFiles)) {
    assert.match(f.url,/^https:\/\/github\.com\/[^/]+\/[^/]+\/blob\/([a-f0-9]{40}|v\d+\.\d+\.\d+)\//);
    assert.match(f.sha256,/^[a-f0-9]{64}$/);
    assert.equal(sourceMark(id+':1-'+f.lines).b,f.lines);
    assert.throws(()=>sourceMark(id+':1-'+(f.lines+1)));
  }
  for(const invalid of ['wm:0','h3:1','hm:3-1','wm:2.3','wm:-1']) assert.throws(()=>sourceMark(invalid));
});

test('spatial stride and logical frame counts remain independent across encoding and decoding',()=>{
  const w=executionTree('wan'),h=executionTree('h3');
  const time=(tree,id)=>outputPort(tree,id).axes[1][1];
  const ids=['pad','vae3','vae6','vae9','decode9','decode13','decode17','rgb'];
  assert.deepEqual(ids.map(id=>time(w,id)),['F','F','2T−1','T','2T−1','F','F','F']);
  for (let i=0;i<20;i++) assert.equal(time(h,'vae'+i),1);
  assert.equal(readPort(h,'vae19','refNoise').key,outputPort(h,'refNoise').key);
  assert.equal(readPort(w,'vae20','conditioning').key,outputPort(w,'noise').key);
  assert.throws(()=>readPort(w,'tokenize','t50',outputPort(w,'tokenize','t51')),/张量轴/);
  assert.throws(()=>readPort(h,'vaeStats','vae0',outputPort(h,'vaeStats','vae19')),/张量轴/);
  assert.throws(()=>readPort(h,'amp1','amp2',outputPort(h,'amp2')),/张量轴/);
});

test('live ports at a cut agree with a sweep of every instantiated read, including earlier calls and the returned video',()=>{
  for (const model of models) {
    const t=executionTree(model,2,20),{clock}=t;
    const key=(id,birth,reader)=>birth+'/'+outputPort(t,id,reader).key;
    const start=new Map(), active=new Map(), until=new Map(), sample=new Set();
    for(let i=0;i<clock.total;i++) {
      const p=clock.at(i);
      if(p.zone==='request'||p.zone==='decode'||(p.step===2&&p.layer===20)||i%811===0||
        (['entry','output'].includes(p.zone)&&[0,1,2,t.spec.calls-1].includes(p.step))) sample.add(i);
      for(const a of inputPoints(t,p)) {
        const k=key(a.id,a.index,p.id);
        if(!start.has(a.index)) start.set(a.index,new Set());
        start.get(a.index).add(k);
        until.set(k,i);
      }
    }
    for(let i=0;i<clock.total;i++) {
      for(const k of start.get(i)||[]) active.set(k,until.get(k));
      for(const [k,end] of active) if(end===i) active.delete(k);
      if(!sample.has(i)) continue;
      const p=clock.at(i);
      const cut=retainedAt(t,p);
      if(cut.now!==i+1) {
        // One joint projection can expose several results at once.
        assert.equal(clock.tickAt(cut.now-1),clock.tickAt(i));
        sample.add(cut.now-1);
        continue;
      }
      const actual=cut.values.map(n=>key(n.id,n.origin,clock.at(n.last).id)+'/'+n.last);
      assert.deepEqual(sorted(actual),sorted([...active].map(([k,v])=>k+'/'+v)),model+' '+i+' '+p.id);
    }
    assert.equal(active.size,0);
    const v=instructions(t,'q');
    const atRotation=retainedIn(v,at(v,'qrope'));
    assert.ok(atRotation.values.some(a=>a.id===at(v,'vheads').id && a.outside));
    assert.ok(!atRotation.values.some(a=>a.id===at(v,'q').id));
    if(model==='h3') {
      const after=id=>sorted(retainedAt(t,clock.at(clock.indexOf(id))).values.map(n=>n.id));
      assert.deepEqual(after('rgb'),['mono','rgb']);
      assert.deepEqual(after('sampleRate'),['rgb','sampleRate','stereo']);
      assert.deepEqual(after('delivery'),[]);
      const joint=executionTree('h3',0,0,{fused:true});
      const cut=retainedAt(joint,joint.clock.at(joint.clock.indexOf('q')));
      assert.ok(['q','k','v'].every(id=>cut.values.some(v=>v.id===id)));
    }
  }
});

test('image splitting, placement and interleaved phases preserve the feature and position axes',()=>{
  const t=executionTree('h3',2,20);
  const prepare=instructions(t,'visionPatch'), merger=instructions(t,'merge'), side=instructions(t,'vision8');
  assert.equal(step(prepare,'对齐视觉塔类型').spec.width,3*2*16*16);
  assert.equal(step(prepare,'展平卷积输出').spec.width,1152);
  const joint=step(prepare,'叠加位置编码');
  assert.deepEqual(joint.inputs,[step(prepare,'展平卷积输出').id,step(prepare,'拼接各图位置').id]);
  assert.ok(step(merger,'先归一化').tick<step(merger,'合并相邻 2 × 2').tick);
  assert.ok(step(side,'合并相邻 2 × 2').tick<step(side,'合并后 LayerNorm').tick);
  for(const v of [merger,side]) {
    assert.equal(step(v,'合并相邻 2 × 2').spec.width,4*1152);
    const fc=step(v,'逐行投影');
    assert.equal(fc.spec.width,4608);
    assert.equal(v.nodes.get(fc.last).label,'GELU 激活');
    assert.equal(v.nodes.get(fc.last).spec.width,4608);
  }
  const tokens=instructions(t,'tokens');
  const split=step(tokens,'按图拆视觉行');
  assert.equal(split.spec.width,5120);
  assert.ok(split.inputs.includes(step(tokens,'读回每张图行数').id));
  const fill=step(tokens,'按掩码填入特征');
  assert.ok(fill.inputs.includes(step(tokens,'核对元素总数').id));
  assert.ok(fill.inputs.includes(step(tokens,'对齐图像掩码设备').id));
  assert.deepEqual(sorted(step(tokens,'取逐行视觉位置').receivers.map(g=>g.id)),['tap0','tap1','tap2']);
  const map=instructions(t,'languageMap'), trig=step(map,'自拼接到头宽');
  assert.equal(trig.spec.width,128);
  assert.equal(step(map,'交错写入高度角').spec.width,64);
  assert.ok(step(map,'交错写入高度角').tick<step(map,'交错写入宽度角').tick);
  const co=step(map,'余弦与缩放'), si=step(map,'正弦与缩放');
  assert.ok(co.tick<si.tick);
  assert.deepEqual(co.inputs,si.inputs);
  assert.deepEqual(co.inputs,[trig.id]);
  assert.equal(at(map,'languageMap').receivers.length,64);
});

test('Wan separates original grid, request capacity and packed K/V row count at every consumer',()=>{
  const t=executionTree('wan',1,20);
  const port=id=>outputPort(t,id);
  const readers=id=>valueLife(t,t.records.get(id)).groups.map(g=>[g.id,g.count]);
  assert.deepEqual(readers('position'),[['qrope',40],['krope',40],['vout',1]]);
  assert.deepEqual(readers('freqs'),[['qrope',40],['krope',40]]);
  assert.deepEqual(readers('validLength'),[['patch',1],['kPacked',40],['vPacked',40],['scores',40]]);
  assert.equal(port('patchRows').label,'M × 5120');
  assert.equal(port('patch').label,'N × 5120');
  assert.equal(port('qPacked').label,'N × 40 × 128');
  assert.equal(port('kPacked').label,'M × 40 × 128');
  assert.equal(port('vPacked').label,'M × 40 × 128');
  assert.equal(port('prob').label,'40 × N × M');
  assert.equal(port('context').label,'N × 40 × 128');
  assert.equal(port('crossprob').label,'40 × N × 512');
  assert.equal(alignmentFor(t,'vPacked','context','vheads').match.status,'axes');
  assert.match(drawAlignment(alignmentFor(t,'prob','context')),/对齐键轴 M/);
  assert.match(drawAlignment(alignmentFor(t,'vPacked','context')),/M × 128/);
  assert.match(drawAlignment(alignmentFor(t,'kPacked','scores')),/128 × M/);
  assert.match(drawAlignment(alignmentFor(t,'crossprob','crosscontext')),/对齐键轴 512/);
  assert.match(drawAlignment(alignmentFor(executionTree('h3'),'prob','context')),/对齐键轴 N/);
  for(const backend of ['normal','fa2']){
    const v=instructions(t,'context',backend);
    const sequence=['qPacked','kPacked','vPacked','scores'];
    for(const [i,id] of sequence.entries()) if(i) assert.ok(at(v,sequence[i-1]).tick<at(v,id).tick);
    for(const key of ['K','V']) assert.equal(step(v,'截取有效 '+key).spec.label,'M × 40 × 128');
  }
});
