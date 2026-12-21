// Source order of one unfurled request. The string form is a single stop.
// Arrays contain INDEPENDENT results close together in the source. Preserve
// evaluation order within a band. A fused pair has no intra-call ordering.
// Repeats are instantiated arithmetically by executionClock.
export function programRows(tree) {
  const wan=tree.model==='wan';
  const flow=tree.leaves.filter(n=>!n.jump);
  const section=name=>flow.filter(n=>n.zone===name).map(n=>n.id);
  const stack=name=>flow.filter(n=>n.unit?.stack===name).map(n=>n.id);
  const request=section('request');
  const combine=(a,b)=>{
    const i=request.indexOf(a);
    if(i<0||request[i+1]!==b) throw Error('准备顺序有误 '+a);
    request.splice(i,2,[a,b]);
  };
  combine('prompt','image');
  if (wan) combine('noise','mask');
  else combine('wordRows','visionPatch');
  // Wan model.py:445–490. H3 transformer_minimax_h3.py:666–697.
  const entry=wan ? [
    'clock','freqs','concat','patchConv','position','patchRows','validLength','patch','time','mod','padText','textUp','text',
  ] : [
    'clock','poswave',['video','audio','embed'],...stack('refine'),'refined','patch','time','mod','adaIndex',
  ];
  const block=[
    ['residual','params'],'norm','conditioned',
    // Wan completes each nested expression on 138, 139, 140 before
    // evaluating the two RoPE arguments. H3's default unfused branch
    // projects all three, then splits all three, then normalizes Q and K.
    ...(wan ? [
      'q','qnorm',['qheads','k'],'knorm',['kheads','v'],['vheads','qrope','krope'],
      ['qPacked','kPacked','vPacked'],
    ] : [
      ['q','k','v'],['qheads','kheads','vheads'],['qnorm','knorm'],['qrope','krope'],
    ]),
    'scores','scaled','prob','context','out','gate','afterSelf',
    ...(wan ? ['ln3',['crossq','crossk','crossv'],'crossscores','crossscaled','crossprob','crosscontext','crossout','afterCross'] : []),
    'norm2','affine',...(wan?['up']: [['up','glu'],'silu']),'act','down','ffgate','afterFFN',
  ];
  const output=wan ? ['final','scale','vhead','vout','nextV'] : [
    'final','scale','vhead',['vout','ahead'],'aout','targetV','nextV','nextA',
  ];
  // FL2VA first restores BOTH layouts (decoders.py:107–126), then
  // executes the video decoder before the audio decoder (blocks:638).
  const decode=wan ? section('decode') : [
    ['unpack','mono'],'videoIn','videoAngles',...stack('decoder'),'pixels','rgb','audioIn',...stack('amp'),'wave','stereo','sampleRate','delivery',
  ];
  const rows=[], visited=new Set();
  for (const [zone,steps] of Object.entries({request,entry,block,output,decode})) {
    for(const item of steps) {
      const ids=Array.isArray(item)?item:[item];
      const row=ids.map(id=>{
        const n=tree.records.get(id);
        if (!n || n.zone!==zone || visited.has(id) || n.jump || n.group) throw Error('无效源码落点 '+id);
        for (const a of n.reads) {
          if (!visited.has(a) && !tree.records.get(a)?.jump) throw Error('读取早于生产 '+a+' → '+id);
        }
        return n;
      });
      const fused=!wan && (ids[0]==='up'||(tree.fused&&ids[0]==='q'));
      const simultaneous=ids[0]==='prompt'||fused;
      for (const [i,n] of row.entries()) {
        visited.add(n.id);
        n.offset=simultaneous ? 0 : (i-(row.length-1)/2)/8;
        n.parallel=ids.length>1?ids:null;
        n.fused=fused;
      }
      rows.push(row);
    }
  }
  if (visited.size!==flow.length) throw Error('未编排的操作 '+flow.filter(n=>!visited.has(n.id)).map(n=>n.id));
  return rows;
}
