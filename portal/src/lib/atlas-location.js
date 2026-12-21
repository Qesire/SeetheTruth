import { units } from './atlas-repeats.js';

// The owner of an input is the producing call. In particular a ready
// rotary table can be older than both the selected block and its reader.
export function moduleAddress(tree, view, node) {
  if (node.location) return node.location;
  const origin = node.point;
  const op = tree.records.get(origin?.id || node.focus || node.op || node.id);
  const step = (origin?.step ?? node.step ?? tree.step) + 1;
  const layer = (origin?.layer ?? node.layer ?? tree.layer) + 1;
  const here = '预测 ' + step;
  const at = (area, context = here) => ({ area, context });
  if (node.run && !['step','layer'].includes(node.run.stack)) {
    return at(node.label, node.zone === 'decode' ? '末步后' : '请求准备');
  }
  const first = tree.records.get(node.members?.[0]) || op;
  const last = tree.records.get(node.members?.at(-1)) || op;
  if (!origin && first.jump && first.jump.unit === last.jump?.unit) {
    const a = first.jump.index + 1, b = last.jump.index + 1;
    const span = a === b ? a : a + '–' + b;
    return first.jump.unit === 'layer' ? at('主干 · 第 ' + span + ' 层') : at('完整主干与采样', '预测 ' + span);
  }
  const section = op.zone === 'request' ? '请求准备' : op.zone === 'decode' ? '末步后' : here;
  if (!origin && (node.group || view?.kind==='math')) {
    const stack=node.id==='m-text' && tree.model==='wan'?'t5':op.id;
    const count=units(tree,stack).length;
    if (count) return at(tree.records.get(stack).label+' · 1–'+count+(['amp','vae','decode'].includes(stack)?' 级':' 层'),section);
  }
  if (op.unit) {
    const { stack, index, row } = op.unit;
    const label = tree.records.get(stack).label;
    if (stack === 't5' && row.kind !== 't5_block') return at(label + ' · ' + (index === 0 ? '嵌入' : index === 25 ? '末端归一化' : '取有效行'), section);
    const numbered = ['vision','language','refine','decoder','t5'].includes(stack);
    const ordinal = index + (stack === 't5' ? 0 : 1);
    return at(label + ' · 第 ' + ordinal + (numbered ? ' 层' : ' 级'), section);
  }
  if (/^tap\d+$/.test(op.id)) return at('图文第 ' + (Number(op.id.slice(3))+1) + ' 层后 · 视觉注入', section);
  const name = tree.records.get(op.parents.at(-1))?.label;
  if (op.zone === 'block') {
    const module = name || (op.id === 'residual' ? '残差入口' : op.id === 'params' ? '时间调制' : op.label);
    return at('主干第 ' + layer + ' 层 · ' + module);
  }
  if (op.id === 'condition' || op.id==='finalText') {
    const index=tree.records.get(op.reads[0]).unit.index;
    return at('图文编码 · 第 '+(index+1)+(op.id==='condition'?' 层读出':' 层后'), section);
  }
  if (op.zone === 'entry') return at('主干入口 · ' + (op.id === 'poswave' || op.id === 'freqs' ? '旋转表' :
    ['mod','adaIndex','time','clock'].includes(op.id) ? '时间调制' : '输入装配'));
  if (op.zone === 'output') return at('末层后 · ' + (name || '采样更新'));
  if (op.zone === 'decode') return at(name || '解码输出', section);
  return at(name || (op.group ? op.label : '请求输入'), section);
}
