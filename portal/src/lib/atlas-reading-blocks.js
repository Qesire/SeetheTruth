import {distinctLines} from './atlas-manuscript.js';

// A single aligned display may move through an entire transformer block.
// Split only at reviewed equation boundaries, never inside a fraction,
// matrix, case distinction, or a continuation of the same equation.
const splits = {
  'atlas-modules:7':[10],
  'atlas-modalities:26':[29],
  '04_SELF_ATTENTION:41':[44],
  '04_SELF_ATTENTION_LAB:27':[30,32],
  '05_CROSS_ATTENTION:31':[33],
  '06_FFN:82':[85,86,87,88],
  '06B_H3_FFN:40':[43,44,45],
  '06_FFN_LAB:35':[38,39,40],
  '07A_WAN_WHOLE_MODEL:21':[26,29,32,35],
  '07B_H3_WHOLE_MODEL:53':[56],
  '07B_H3_WHOLE_MODEL:65':[68],
  '05G_H3_EXECUTION_MECHANISM_REVIEW:91':[93,94],
  '05G_H3_EXECUTION_MECHANISM_REVIEW:103':[105,106],
  '05G_H3_EXECUTION_MECHANISM_REVIEW:111':[113,114],
  '08A_H3_CAUSAL_LIFECYCLE:152':[154],
};

function at(start,end=start) {
  return {start:{line:start,column:1},end:{line:end,column:1}};
}

function flowChart(node) {
  const edges=[], labels=new Map();
  // The four original diagrams use a directed edge per source line. Keep
  // each cause and effect on that line, including repeated references.
  for (const [i,value] of node.value.split('\n').entries()) {
    if (!i || !value.trim()) continue;
    const line=node.position.start.line+1+i;
    const parts=value.trim().match(/^(\w+)(?:\["?([^"\]]+)"?\])?\s*-->(?:\|([^|]+)\|)?\s*(\w+)(?:\["?([^"\]]+)"?\])?$/);
    if(!parts) throw Error('Review flow chart at L'+line);
    const [,source,a,via,target,b]=parts;
    if(a) labels.set(source,a);
    if(b) labels.set(target,b);
    edges.push({line,source,target,via});
  }
  const children=edges.map(({line,source,target,via})=>{
    if(!labels.has(source)||!labels.has(target)) throw Error('Unresolved flow vertex');
    const text=value=>({type:'text',value});
    const arrow={type:'emphasis',children:[text(via?'→ '+via+' →':'→')]};
    return {type:'listItem',position:at(line),children:[{type:'paragraph',
      children:[text(labels.get(source)),arrow,text(labels.get(target))]}]};
  });
  return {type:'list',ordered:false,spread:false,children,data:{hProperties:{className:['ar-relations']}}};
}

export function readingBlocks(md,syntax,markdown,id) {
  const lines=markdown.split('\n'), legacy=distinctLines(id);
  syntax.children=syntax.children.flatMap(n=>{
    const start=n.position.start.line, end=n.position.end.line;
    if(n.type==='code' && n.lang==='mermaid') return flowChart(n);
    if(n.type==='paragraph' && (Object.keys(legacy).some(k=>k>=start&&k<=end) ||
        id==='02_FLOW_MATCHING_AND_SAMPLING' && start===78)) {
      const paragraphs=[];
      for(let i=start;i<=end;i++) {
        if(legacy[i]) paragraphs.push({type:'math',value:legacy[i],position:at(i)});
        else {
          const local=md.parse('\n'.repeat(i-1)+lines[i-1]);
          paragraphs.push(...local.children);
        }
      }
      return paragraphs;
    }
    const cuts=splits[id+':'+start];
    if(n.type!=='math'||!cuts) return n;
    return [start,...cuts].map((line,i)=>{
      const next=cuts[i] || end;
      const value=lines.slice(i?line-1:start,next-1).join('\n')
        .replace(/\\(?:begin|end)\{aligned\}/g,'').replace(/&/g,'').trim()
        .replace(/(?:\\\\|\\q(?:q)?uad)\s*$/,'').trim();
      if(!value || value.includes('$$')) throw Error('Review equation at '+id+':'+line);
      return {type:'math', value, position:at(line,cuts[i]?next-1:end), continued:!!i};
    });
  });
}
