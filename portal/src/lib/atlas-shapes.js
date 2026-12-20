// Keep the top and bottom edges flat at the centre so that contacts stay
// aligned. The sides carry the semantics, which survive monochrome export.
export const profiles={
  read:'输入', write:'写回', move:'搬运或换轴', join:'合流', split:'拆分', state:'保留状态',
  call:'模块', compute:'计算', inside:'调用内的数学分解',
};
export function profile(n) {
  const id=n.id;
  if(n.group||n.jump||n.unit && !['slice','split','resample','normalize','denormalize'].includes(n.unit.row.kind)) return 'call';
  if (['prompt','image','canvas','vnoise','anoise','grid','clock','wordRows','t50','vaeStats'].includes(id)) return 'read';
  if (['framePixels','qwenInputs','tokenize','qPacked','kPacked','vPacked'].includes(id)) return 'move';
  if (['t5Lengths','visionMap','languageMap','videoAngles'].includes(id)) return 'state';
  if (['nextV','nextA','rgb','stereo','sampleRate','delivery'].includes(id)) return 'write';
  if (['conditioning','reference','condition','residual','text','noise','mod','refined'].includes(id)) return 'state';
  if (['params','qheads','kheads','vheads','mono'].includes(id)||n.unit?.row.kind==='split') return 'split';
  if (['afterSelf','afterCross','afterFFN','concat','merge','tokens','tap0','tap1','tap2'].includes(id)
      || id==='act' && n.reads.length>1 || id==='patch' && n.reads.length>2) return 'join';
  if (['pad','mask','padText','freqs','patchRows','validLength','textTags','vrows','arows','unpack','vout','aout','targetV','layout','position','adaIndex','t526'].includes(id)) return 'move';
  if (/^(cross)?(scores|scaled|prob)$/.test(id)) return 'inside';
  return 'compute';
}

export function outline(kind,width,h) {
  const r=width/2, l=-r, c=h/2;
  switch(kind) {
    case 'read': return `M${l+15} 0H${r}L${r-15} ${h}H${l}Z`;
    case 'write': return `M${l} 0H${r-15}L${r} ${h}H${l+15}Z`;
    case 'move': return `M${l+12} 0H${r-12}L${r} ${c} ${r-12} ${h}H${l+12}L${l} ${c}Z`;
    case 'join': return `M${l+6} 0H${r-6}q6 0 6 6v${c-5}L${r-19} ${h}H${l+19}L${l} ${c+1}V6q0-6 6-6Z`;
    case 'split': return `M${l+19} 0H${r-19}L${r} ${c-1}V${h-6}q0 6-6 6H${l+6}q-6 0-6-6V${c-1}Z`;
    case 'state': return `M${l} 0H${r-19}q19 0 19 19V${h-19}q0 19-19 19H${l}Z`;
    default: {
      const a=kind==='call'?11:c;
      return `M${l+a} 0H${r-a}Q${r} 0 ${r} ${a}V${h-a}Q${r} ${h} ${r-a} ${h}H${l+a}Q${l} ${h} ${l} ${h-a}V${a}Q${l} 0 ${l+a} 0Z`;
    }
  }
}

export function lane(id) {
  const m=/^(?:cross)?([qkv])(?:heads|norm|rope|Packed)?$/.exec(id);
  if (m) return {q:-1,k:0,v:1}[m[1]];
  return null;
}
