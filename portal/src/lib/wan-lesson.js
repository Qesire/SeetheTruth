import {baseline, condition, intervene, inspectEdge, headProbe, mergeProbe, propagation, tensorSlice, editableSnapshot} from './wan-self-attention.js';
import {pct, inputFigure, projectionFigure, headFigure, rotationFigure, routeFigure,
  rowNumbers, readoutFigure, writeFigure, mergeFigure, spreadFigure, tensorFigure} from './wan-figures.js';

export function mountLesson(root, runtime, signal) {
  const {core, nd, snapshots, graphLayout} = runtime;
  const get = name => root.querySelector('[data-'+name+']');
  const value = key => get(key).value;
  const num = key => Number(value(key));
  const set = (key, v) => { get(key).value = String(v); };
  const stage = name => root.querySelector('[data-stage="'+name+'"]');
  const status = get('state'), ready = get('ready');
  const keys = [...root.querySelectorAll('[data-key]')];
  const base = baseline(core);
  let reference, accepted, config, edit;
  const nodeSelect = get('node-id');
  nodeSelect.replaceChildren();
  for (const step of core.observe(base).sources.find(s => s.kind === 'tensor_computation').steps) {
    nodeSelect.add(new Option((step.index+1)+' · '+step.id,step.id,step.id==='after_self',step.id==='after_self'));
  }
  let selected=2;
  function inspect() {
    if (!get('inspect').open || !accepted) return;
    try {
      const slice=tensorSlice(core,reference,accepted,value('node-id'),selected);
      get('tensor').innerHTML=tensorFigure(slice,value('tensor-mode'));
    } catch (error) {
      get('tensor').textContent='此坐标未通过复核，请重新选择节点。';
      console.error(error);
    }
  }
  get('inspect').addEventListener('toggle',inspect,{signal});
  function plot(name, html, label) {
    const figure = stage(name);
    figure.querySelector('[data-plot]').innerHTML = html;
    figure.querySelector('[data-linkage]').textContent = label;
  }
  function drawHeads() {
    const amplitude = num('amplitude');
    get('amp').value = String(amplitude);
    plot('heads',headFigure(headProbe(nd,amplitude)), '独立对照 · 只算 RMSNorm');
  }
  function render() {
    const i=num('query'), j=num('source'), d=num('channel');
    const mode=value('mode'), amount=num('offset');
    const rotate=value('rotation')==='on', gate=num('gate');
    const newConfig=[rotate,gate].join('/');
    const newEdit=[newConfig,j,mode,amount].join('/');
    if (newConfig!==config) {
      reference=condition(core,base,rotate,gate);
      config=newConfig;
    }
    if (newEdit!==edit || !accepted) {
      accepted=intervene(core,reference,j,mode,amount);
      edit=newEdit;
    }
    const view=inspectEdge(reference,accepted,i,j,d);
    const {a,b,scoresChanged,weightsChanged}=view.diff;
    const bound=Math.max(...a.prob,...b.prob);
    const settings=[!rotate?'关闭旋转':'',gate===0?'门控置零':gate===-1?'门控反号':''].filter(Boolean);
    get('conditions').hidden=!settings.length;
    get('conditions').textContent='两次前向均'+settings.join('、');
    keys.forEach((cell,k)=>{
      const role=k===i && k===j?'i = j':k===i?'观察 i':k===j?'改动 j':'';
      cell.dataset.observer=String(i===k);
      cell.setAttribute('aria-pressed',String(j===k));
      cell.setAttribute('aria-label',`位置 ${k} ${role}，权重从 ${pct(a.prob[k])} 到 ${pct(b.prob[k])}`);
      cell.querySelector('[data-role]').textContent=role;
      cell.querySelector('[data-old]').textContent=pct(a.prob[k]);
      cell.querySelector('[data-new]').textContent=pct(b.prob[k]);
      cell.querySelectorAll('i').forEach((bar,idx)=>bar.style.width=100*(idx?b:a).prob[k]/bound+'%');
    });
    get('count').textContent=`第 ${i} 行有 ${scoresChanged} 个分数、${weightsChanged} 个权重发生变化。`;
    get('note').textContent=!amount?'偏移为零，两次前向的输入相同。':
      mode==='row'?'LayerNorm 消去了共同偏移。把 i 设为 j，检查写回时的残差旁路。':
      i===j?'查询也改变了，因此每个键都要重新与它匹配。':
      `查询保持原值。键 ${j} 的权重从 ${pct(a.prob[j])} 变为 ${pct(b.prob[j])}，其余权重都乘 ${(1/view.denominatorRatio).toFixed(5)}。`;
    get('spread').innerHTML=spreadFigure(propagation(view),i,j,rotate);
    const label=`i = ${i}　j = ${j}　d = ${d}`;
    plot('input',inputFigure(view),`j = ${j}　d = ${d}`);
    plot('projection',projectionFigure(view,value('branch'),num('factor')),`j = ${j}　d = ${d}`);
    plot('rotation',rotationFigure(view,num('axis'),rotate),`i = ${i}　j = ${j}`);
    const rowFocus = [...root.querySelectorAll('[data-row]')].indexOf(document.activeElement);
    plot('routing',routeFigure(view,value('view')),`i = ${i}　j = ${j}`);
    if (rowFocus>=0) stage('routing').querySelectorAll('[data-row]')[rowFocus].focus({preventScroll:true});
    get('numbers').innerHTML=rowNumbers(view);
    const focus=value('key-focus')==='j'?j:num('key-focus');
    plot('readout',readoutFigure(view,focus,value('order')),label);
    plot('write',writeFigure(view,num('mix')),label);
    plot('merge',mergeFigure(mergeProbe(nd,view,value('merge'))),
      value('merge')==='live'?label:'独立对照 · 三位置');
    inspect();
    status.hidden=true;
    ready.hidden=false;
    get('edit').disabled=false;
    get('transfer').textContent='';
    root.dataset.loaded='true';
  }
  function draw() {
    try { render(); } catch(error) {
      accepted=undefined;
      get('edit').disabled=true;
      status.hidden=false;
      status.textContent='本次计算未通过复核。请恢复示例。';
      root.dataset.loaded='false';
      console.error(error);
    }
  }
  root.addEventListener('change',e=>{
    if (e.target===nodeSelect || e.target===get('tensor-mode')) {
      if (e.target===nodeSelect) selected=0;
      inspect();
    } else if (e.target.tagName==='SELECT') draw();
  },{signal});
  get('amplitude').addEventListener('input',drawHeads,{signal});
  root.addEventListener('click',event=>{
    const button=event.target.closest('button');
    if (!button || !root.contains(button)) return;
    const data=button.dataset;
    if ('index' in data) {
      selected=Number(data.index);
      inspect();
      get('tensor').querySelector('[aria-pressed="true"]')?.focus({preventScroll:true});
      return;
    }
    if ('reset' in data) {
      selected=2;
      for (const slider of root.querySelectorAll('wan-frequency input')) {
        slider.value=slider.defaultValue;
        slider.dispatchEvent(new Event('input',{bubbles:true}));
      }
      for (const select of root.querySelectorAll('select')) {
        select.value = ([...select.options].find(o=>o.defaultSelected) || select.options[0]).value;
      }
      set('amplitude',3);
      drawHeads();
    } else if ('key' in data) set('source',data.key);
    else if ('row' in data) set('query',data.row);
    else if ('observe' in data) {
      const j=num('source');
      set('query',data.observe==='self'?j:(j===0?1:0));
      if (data.observe==='self' && button.closest('[data-stage="write"]')) set('channel',0);
    } else if ('preset' in data) {
      set('mode',data.preset==='row'?'row':'channel');
      set('offset',data.preset==='zero'?0:2);
    } else return;
    draw();
  },{signal});
  get('edit').addEventListener('click',()=>{
    if (!accepted) return;
    try {
      const snapshot=editableSnapshot(core,snapshots,graphLayout,accepted);
      const route=snapshots.route(core,snapshot);
      if (!snapshots.restore(core,snapshot).restored || route!=='learn.html') throw Error();
      sessionStorage.setItem(snapshots.HANDOFF_KEY, JSON.stringify(snapshot));
      location.assign((root.dataset.workbench || '/')+route+'?portal=edit-graph');
    } catch {
      get('transfer').textContent='工作台交接失败，当前结果仍可查阅。';
    }
  },{signal});
  drawHeads();
  draw();
}
