import { cueList, lectureCues } from './atlas-cues.js';
import { essays } from './atlas-math.js';

// Operations within the same paragraph can have different bubbles. A change
// of zoom or a repeated block should not send the reader to a distant chapter.
// Exact occurrences in the open text take precedence over this equivalence.
const beside = {
  canvas:'image', t5Lengths:'tokenize', freqs:'position', validLength:'patchRows',
  padText:'text', kheads:'knorm', vheads:'v', qPacked:'qheads', kPacked:'kheads', vPacked:'vheads',
  prepareText:'prompt', tap0:'merge', tap1:'merge', tap2:'merge', textTags:'condition',
  embed:'time', qheads:'qnorm', videoAngles:'videoIn',
  encode:'image', initial:'vnoise', t5:'t50', vae:'vae0', entry:'patch', before:'residual',
  after:'afterFFN', attention:'scores', cross:'crossq', write:'up', head:'vhead',
  later:'nextV', vision:'visionPatch', language:'lang0', refine:'refine0',
  decoder:'decoder0', amp:'amp0', sound:'mono',
};

function nearby(n, model) {
  if (n.jump) return n.jump.unit==='step'?'nextV':'afterFFN';
  if (n.unit) {
    const key=n.unit.stack;
    if (key==='t5' && n.unit.index>23) return 't526';
    if (key==='language') return n.unit.index===49?'condition':'lang0';
    if (key==='vision') return 'visionMap';
    if (key==='vae' && model==='h3' && n.unit.index>=17) return 'vaeStats';
    if (key==='decode' && n.unit.index>=23) return 'rgb';
    return key+'0';
  }
  if (n.id==='decode') return model==='wan'?'decode0':'unpack';
  if (n.id==='prior') return 'nextV';
  if (n.id==='noise' && model==='h3') return 'vnoise';
  return beside[n.id];
}

export function createConcordance(books, model) {
  const allowed = Object.values(books).filter(b=>b.model===model || b.model==='shared');
  const catalog = new Map([
    ...allowed.map(b=>[b.id,b]),
    ...essays.map(e=>[e.slug,{id:e.slug,title:e.name+' · '+e.prompt,essay:e.id,model:'shared'}]),
  ]);
  const lists = new Map();
  const marks = id => {
    if (!catalog.has(id) || !Object.hasOwn(lectureCues,id)) return [];
    if (!lists.has(id)) lists.set(id,cueList(id,model));
    return lists.get(id);
  };
  function bind(book) {
    const cues=marks(book.id);
    let j=0;
    return book.steps.map(s=>{
      while (cues[j+1] && cues[j+1].start<=s.line) j++;
      return {...s,op:cues[j].op};
    });
  }
  function locate(point, current, line=1, range) {
    const alternate=nearby(point,model);
    const [start,end]=(range||point.lecture.lines).split('-').map(Number);
    // First try the current chapter, then the implementation's canonical
    // source. An exact match in a different book beats a broad stage match.
    const preferred=[current, point.lecture.id, ...allowed.map(b=>b.id)];
    for (const op of [point.id,alternate,beside[alternate]]) {
      if (!op) continue;
      for (const id of new Set(preferred)) {
        const refs=marks(id).filter(c=>c.op===op);
        if (!refs.length) continue;
        const near=id===current && !range?line:start;
        const distance=x=>Math.abs(x.start-near);
        const inRange=refs.filter(c=>c.start>=start && c.start<=end);
        const choices=(id!==current || range) && inRange.length?inRange:refs;
        const pick=choices.reduce((best,x)=>distance(x)<distance(best)?x:best);
        return {id,line:pick.start,op};
      }
    }
    return {id:point.lecture.id,line:start,op:point.id};
  }
  return {catalog,bind,locate};
}

// A line can fall inside a multi-line formula, between two paragraphs or
// in a table. Use the containing block, otherwise its next visible line.
export function stepAt(steps, line) {
  const i=steps.findIndex(s=>s.line>=line);
  if (i<0) return steps.length-1;
  if (steps[i].line===line || !i) return i;
  return steps[i-1].end>=line ? i-1 : i;
}
