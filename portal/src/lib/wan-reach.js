import {original,paired,defaults} from './wan-cross-attention.js';
import {condition} from './wan-self-attention.js';

export const choices = {
  self: {
    video: ['改一处特征','前一帧只有 C 的投影改变。与 C 相关的匹配落在一行一列。各行重新分配份额后，变化传到了后一帧。'],
    gate: ['同时关掉门控','两次运行都把门控置零。匹配和读出仍发生变化，传到后一帧的更新却在写回前被挡住。C 自己的变化沿旁路保留。'],
    row: ['整行一起平移','把 C 的全部通道加上同一个量。归一化减去了这次平移，连匹配都保持原样。C 自己仍有旁路。']
  },
  cross: {
    local: ['自注意力之后改视频','只有 C 带着新查询读文字。其他位置继续读取相同的表，拿回原来的结果。'],
    video: ['提前到自注意力之前','自注意力先把 C 的变化传开了。本例中，其他位置也带着新查询来读同一份文字。'],
    text: ['只改文本上下文','各处查询保留原样，同一行文本提供的新键和值却能被大家同时读到。']
  },
};

// Each shade reports changed support, never a relative size or an inferred
// attention correspondence. Compute both states on the verified native graph.
export function reader(core) {
  const base=original(core), cache=new Map();
  return (lesson,action)=>{
    if(!Object.hasOwn(choices,lesson) || !Object.hasOwn(choices[lesson],action))
      throw new RangeError('未知读取实验');
    if(!cache.has(action)) {
      const off=action==='gate';
      const reference=off ? condition(core,base,true,0) : base;
      const {a,b}=paired(core,reference,{...defaults,mode:off?'video':action});
      const cells=id=>a[id].map((row,i)=>row.map((x,d)=>Math.abs(x-b[id][i][d])>1e-10));
      const rows=id=>cells(id).map(row=>row.some(Boolean));
      cache.set(action,{
        self:{s:cells('scaled'),p:cells('prob'),out:rows('context'),end:rows('after_self')},
        cross:{q:rows('cross_q_heads'),k:rows('cross_k_heads'),v:rows('cross_v_heads'),
          p:cells('cross_probabilities'),out:rows('cross_context'),end:rows('after_cross')}
      });
    }
    return cache.get(action)[lesson];
  };
}
