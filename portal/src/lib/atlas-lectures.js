// Anchors refer to the reviewed Markdown bytes. A source bump needs a new
// line audit, even when the filename and lecture ID have not changed.
export const lectureCommit = 'd8cd237a5157d7c4b5b74d5e9c43af4b14424271';
const directory = 'https://github.com/Qesire/FFNDS/blob/' + lectureCommit + '/research/learning_tree/';

export function passage(model, n) {
  const at = (...ids) => ids.some(id => id === n.id || n.parents.includes(id));
  const ref = (id, lines) => ({ id, lines, href: directory + id + '.md#L' + lines.replace('-', '-L') });
  if (model === 'wan') {
    const tower = lines => ref('07A_WAN_WHOLE_MODEL', lines);
    if (at('t5', 'padText', 'textUp', 'text')) return tower('240-247');
    if (at('vae', 'pad', 'mask')) return tower('248-260');
    if (n.stage === 'decode') return tower('261-275');
    if (at('head')) return tower('162-178');
    if (at('position')) return tower('114-144');
    if (at('clock', 'grid') || n.stage === 'loop') return ref('02_FLOW_MATCHING_AND_SAMPLING', '33-50');
    if (at('cross')) return ref('05_CROSS_ATTENTION', at('afterCross') ? '56-71' : '23-55');
    if (at('write')) return ref('06_FFN', at('affine', 'norm2') ? '25-36' : at('ffgate', 'afterFFN') ? '49-66' : '37-48');
    if (at('attention')) return ref('04_SELF_ATTENTION', at('qrope', 'krope') ? '33-51' :
      at('out', 'gate', 'afterSelf') ? '78-93' : '21-32');
    if (n.stage === 'encode' || n.stage === 'entry') return ref('01_INPUT_BRANCHES', '7-29');
    return tower('15-53');
  }
  const tower = lines => ref('07B_H3_WHOLE_MODEL', lines);
  if (at('refNoise', 'reference')) return ref('02B_H3_INPUT_AND_LOOP', '13-26');
  if (at('vae')) return tower('21-30');
  if (n.stage === 'encode') return tower('7-20');
  if (at('grid', 'clock', 'position')) return ref('02B_H3_INPUT_AND_LOOP', '39-61');
  if (at('params', 'time', 'mod', 'norm', 'conditioned', 'q', 'k', 'v', 'qnorm', 'knorm', 'qrope', 'krope')) return tower('41-49');
  if (n.stage === 'entry') return tower('31-40');
  if (at('scores', 'scaled', 'prob', 'context')) return ref('05B_H3_SINGLE_STREAM', '41-69');
  if (at('write')) return ref('06B_H3_FFN', at('afterFFN', 'ffgate') ? '86-109' : '21-56');
  if (at('head', 'targetV')) return tower('81-90');
  if (n.stage === 'loop') return ref('02B_H3_INPUT_AND_LOOP', '62-89');
  if (n.stage === 'decode') return tower(at('delivery')?'91-110':at('sound', 'stereo','sampleRate') ? '101-110' : '91-100');
  return tower(at('attention', 'residual') ? '41-60' : '73-80');
}
