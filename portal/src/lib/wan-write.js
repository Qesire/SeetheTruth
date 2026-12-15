import { parameter } from './wan-self-attention.js';

export const rows = { car: 2, lamp: 3 };
export const stages = [
  ['input','交叉注意力后'], ['hidden','隐藏激活'], ['gated','门后增量'],
  ['output','加回原行后'], ['next','下层自注意力读出'],
];

const changed = (x,y) => x.some((v,i)=>Math.abs(v-y[i])>1e-10);
function tensors(record) {
  if (!record.numericOk || record.evidence!=='SYNTHETIC_NUMERIC') throw Error('合成计算图执行失败');
  return Object.fromEntries(record.session.trace.steps.map(s=>[s.id,s.values[0][0]]));
}
function replace(graph,id,value) {
  graph.edges=graph.edges.filter(e=>e.to!==id);
  parameter(graph.nodes.find(n=>n.id===id),value);
}

// Intervene at G17 or just after GELU (G19). The same fixed time conditioning
// is broadcast to all eight positions, including in the second attention.
export function localReader(core) {
  const block=core.openPreset('nd_wan_i2v_full_block',{numeric:true});
  const next=core.openPreset('nd_wan_adaln_self_gated',{numeric:true});
  const seed=tensors(block), nextSeed=tensors(next), cache=new Map();
  const attentionTemplate=structuredClone(next.graph);
  for (const id of ['e0','e1','e2'])
    replace(attentionTemplate,id,nextSeed[id].map(()=>nextSeed[id][rows.car].slice()));
  const run=graph=>tensors(core.inspectGraph(graph,{numeric:true,id:'portal_wan-ffn'}));
  function pass(edit,gate) {
    const key=edit+gate;
    if (cache.has(key)) return cache.get(key);
    const graph=structuredClone(block.graph);
    for (const id of ['e3','e4','e5']) {
      // To close the *effective* gate, cancel the block's learned offset.
      const value=id==='e5' && gate==='off'?seed.mod5[0].map(x=>-x):seed[id][rows.car];
      replace(graph,id,seed[id].map(()=>value.slice()));
    }
    if (edit==='hidden') {
      const hidden=structuredClone(pass('base',gate).hidden);
      hidden[rows.car][0]+=1;
      replace(graph,'ffn_act4d',hidden);
    } else if (edit!=='base') {
      const input=structuredClone(seed.after_cross);
      input[rows.car]=input[rows.car].map((x,d)=>x+(edit==='shift'||d===0?1:0));
      replace(graph,'after_cross',input);
    }
    const t=run(graph), attention=structuredClone(attentionTemplate);
    replace(attention,'attention_input',t.after_ffn);
    // Stop at the next readout, before that layer's own residual addition.
    const result={input:t.after_cross,hidden:t.ffn_act4d,gated:t.ffn_gated,
      output:t.after_ffn,next:run(attention).context};
    cache.set(key,result);
    return result;
  }
  return (edit,gate)=>{
    if (!['input','hidden','shift'].includes(edit) || !['on','off'].includes(gate))
      throw RangeError('未知的逐行实验');
    const base=pass('base',gate), variant=pass(edit,gate);
    const flags=Object.fromEntries(stages.map(([id])=>
      [id,base[id].map((row,i)=>changed(row,variant[id][i]))]));
    return {base,variant,flags};
  };
}

// Wan2.2 wan/modules/model.py: Linear -> GELU(approximate='tanh') -> Linear.
export const gelu=x=>.5*x*(1+Math.tanh(Math.sqrt(2/Math.PI)*(x+.044715*x**3)));
const add=(x,y)=>x.map((v,d)=>v+y[d]);
const subtract=(x,y)=>x.map((v,d)=>v-y[d]);
const product=(x,y)=>x.map((v,d)=>v*y[d]);
const gates={on:[1,1],narrow:[.1,1],off:[0,0]};

// Start at z = W1 u + b1. Two hidden channels, two independent output axes.
// Both runs retain the same residual g and output bias b2. Only h is ablated.
export function writePair({strength=1.5,direction='opposite',gate='on',drop='both'}={}) {
  if (!Number.isFinite(strength) || strength<0 || strength>2 ||
      !['same','opposite'].includes(direction) || !Object.hasOwn(gates,gate) ||
      !['first','second','both'].includes(drop)) throw RangeError('未知的通道实验');
  const g=[.4,-.6], bias=[.2,.3], a=gates[gate];
  const w2=[[.8,.45],direction==='same'?[.8,.45]:[-.8,-.45]];
  const h=[gelu(1.5),gelu(strength)];
  const project=(v,i)=>w2[i].map(x=>x*v);
  function forward(hidden) {
    const raw=hidden.map(project).reduce(add,bias);
    return {raw,output:add(g,product(a,raw))};
  }
  const removed=h.map((v,i)=>drop==='both'||drop===['first','second'][i]?v:0);
  const full=forward(h), cut=forward(subtract(h,removed));
  const projected=removed.map(project), before=subtract(full.raw,cut.raw);
  const difference=subtract(full.output,cut.output);
  if (changed(before,add(...projected)) || changed(difference,product(a,before)))
    throw Error('通道写回与差分不一致');
  return {h,terms:h.map(project),projected,before,difference,full,cut};
}
