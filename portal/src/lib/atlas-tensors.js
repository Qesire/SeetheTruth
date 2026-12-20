// Logical ports of one request. Batch, sharding, dtype and physical strides
// are not axes of this drawing. Never infer a width from a translated label.
// Both the size AND identity of each axis participate in a match.
function block(kind, axes, width = null, name = '') {
  const sizes = axes.map(([, length]) => length);
  return { kind, axes, width, label: name || sizes.join(' × '), key: kind + ':' + axes.map(a=>a.join('=')).join('/') };
}
function bundle(items) {
  return { kind:'bundle', items, width:null, axes:[], key:items.map(i=>i.key).join('|'), label:items.map(i=>i.label).join(' ＋ ') };
}

export const rows = (n,d) => block('rows', [['行',n],['特征',d]],d);
export const heads = (n,h,d=128) => block('heads',[['行',n],['头',h],['头内',d]],h*d);
const weights = (h,k) => block('pairs',[['头',h],['查询','N'],['键',k]]);
const control = (label,axes=[]) => block('control',axes,null,label);
const audio = (t,d) => block('audio',[['声道',2],['通道',d],['时间',t]],d);
const grid = (c,suffix='',frames=suffix.endsWith('ᵣ')?1:suffix==='₀'?'F':'T') =>
  block('grid',[['通道',c],['帧',frames],['高','H'+suffix],['宽','W'+suffix]],c);
const stateV = wan => wan ? grid(16) : rows('V',96);
const stateA = () => rows('A',32);
const subs = ['₀','₁','₂','₃','₄'];

function stackOutput(tree, n) {
  const { stack,index,row } = n.unit;
  const wan = tree.model==='wan';
  switch (stack) {
    case 'vision': return rows('P',1152);
    case 'language': return rows('C',5120);
    case 'refine': return rows('C',5376);
    case 'decoder': return rows('B+5',2048);
    case 't5': return rows(row.kind==='slice'?'L':'S',4096);
    case 'amp': {
      let rate=1;
      for (let i=0;i<=index;i++) rate*=tree.records.get('amp'+i).unit.row.rate;
      return audio(rate+'U',row.channels[1]);
    }
    case 'vae': case 'decode': {
      // The H3 posterior has 48 parameters but hands only the sampled
      // 24-channel latent to the next operator.
      if (!wan && n.id==='vae19') return grid(24,'ᵣ');
      let level=0;
      for (let i=0;i<=index;i++) {
        const r=tree.records.get(stack+i).unit.row;
        if (r.strides || r.kind==='resample') level++;
      }
      if (stack==='decode') level=3-level;
      // Count assembled frames separately from spatial halvings. In Wan the
      // first x/y reduction and the last x/y expansion leave time alone.
      // The causal prefix gives F=1+4(T-1). A single H3 anchor stays a
      // single frame even when a convolution uses temporal stride two.
      if (!wan) return grid(row.channels[1],level===4?'ᵣ':subs[level]+'ᵣ',1);
      return grid(row.channels[1],level===3?'':subs[level],['F','F','2T−1','T'][level]);
    }
    default: throw Error('缺少子层接口 '+n.id);
  }
}

// A jump can carry two targets. Resolve only the requested member for
// individual video/audio reads, keeping the pair at a folded call boundary.
export function outputPort(tree,id,to='') {
  const n=tree.records.get(id);
  if (!n || n.group) throw Error('接口需要具体操作 '+id);
  const wan=tree.model==='wan';
  const {heads:h,hidden:d,ffnWidth:f}=tree.spec;
  if (n.unit) {
    if (n.unit.stack==='vision' && to.startsWith('tap')) return rows('P/4',5120);
    return stackOutput(tree,n);
  }
  if (n.jump?.unit==='layer') return rows('N',d);
  if (n.jump || id==='noise') {
    if (wan || ['video','nextV','unpack'].includes(to)) return stateV(wan);
    if (['audio','nextA','mono'].includes(to)) return stateA();
    return bundle([stateV(false),stateA()]);
  }
  switch (id) {
    case 'prompt': return control('提示文字',[['文本','请求']]);
    case 'tokenize':
      if (!to) return bundle([outputPort(tree,id,'t50'),outputPort(tree,id,'t5Lengths')]);
      return control(to==='t50'?'词号':'有效位掩码',[[to==='t50'?'词号':'有效位','S']]);
    case 't5Lengths':return control('有效长度 L',[['样本','1']]);
    case 'image': return block('image',[['通道',3],['高','H₀'],['宽','W₀']],3);
    case 'canvas': return control('帧数 · 画布',[['帧','F'],['高','H₀'],['宽','W₀']]);
    case 'layout': return control('网格与时长',[['帧','T'],['高','H'],['宽','W'],['声道时间','U']]);
    case 'conditioning': return grid(20);
    case 'qwenInputs':case 'prepareText': return control('ID · 网格 · 像素',[['位置','C'],['图块','P']]);
    case 'visionMap':return control('旋转表 · 累计行界',[['行','P'],['头内',72]]);
    case 'languageMap':return control('旋转表 · 因果掩码',[['行','C'],['头内',128]]);
    case 'videoAngles':return block('phase',[['函数',2],['行','B+5'],['旋转',48]],48);
    case 'framePixels':return grid(3,'₀ᵣ');
    case 'vaeStats':
      if (!to) return bundle([outputPort(tree,id,'vae0'),outputPort(tree,id,'vae19')]);
      return control(to==='vae0'?'RGB 均值与标准差':'潜空间均值与标准差',[['通道',to==='vae0'?3:24]]);
    case 'wordRows': return rows('C',5120);
    case 'textTags': return control('图文标签',[['标签','C']]);
    case 'pad': return grid(3,'₀');
    case 'mask': return grid(4);
    case 'visionPatch': return rows('P',1152);
    case 'merge': return rows('P/4',5120);
    case 'tokens':return to.startsWith('tap')?control('视觉位置掩码',[['位置','C']]):rows('C',5120);
    case 'tap0': case 'tap1': case 'tap2': case 'finalText': case 'condition': return rows('C',5120);
    case 'refNoise': return grid(24,'ᵣ');
    case 'reference': return rows('R',96);
    case 'vnoise': return grid(24);
    case 'anoise': return stateA();
    case 'vrows': case 'targetV': case 'nextV': return stateV(wan);
    case 'arows': case 'aout': case 'nextA': return stateA();
    case 'position': return control(wan?'原始分块网格':'N × 3 坐标及行索引',wan?[['轴',3]]:[['行','N'],['坐标',3]]);
    case 'freqs':return block('phase',[['位置','Lθ'],['复数对',64]],64);
    case 'patchConv':return grid(d,'/2');
    case 'patchRows':return rows('M',d);
    case 'validLength':return control('有效行数 M',[['样本','1']]);
    case 'poswave': return block('phase',[['函数',2],['行','N'],['旋转',96]],96);
    case 'adaIndex': return control('调制查表',[['索引','N']]);
    case 'grid': return control(wan?'5 个 σ':'两组 50 点',[['端点',tree.spec.calls+1],['时钟',wan?1:2]]);
    case 'clock': return control(wan?'σₖ · 专家':'本轮噪声时刻',[['时间',wan?1:'I']]);
    case 'concat': return grid(36);
    case 'padText': return rows(512,4096);
    case 'textUp': case 'text': return rows(512,5120);
    case 'embed': case 'refined': return rows('C',d);
    case 'video': return rows('R+V',d);
    case 'audio': return rows('A',d);
    case 'time': return rows(wan?'N':'I',d);
    case 'mod': if (!wan) return rows('I',2688);
      // Wan passes six vectors per row; H3 builds its table inside each block.
      return block('bank',[['行','N'],['组',6],['特征',d]],d);
    case 'params': return block('bank',wan ? [['行','N'],['组',6],['特征',d]]
      : [['时间','I'],['模态',3],['组',6],['特征',d]],d);
    case 'patch': case 'residual': case 'norm': case 'conditioned':
    case 'out': case 'gate': case 'afterSelf': case 'ln3': case 'crossout':
    case 'afterCross': case 'norm2': case 'affine': case 'down': case 'ffgate':
    case 'afterFFN': case 'final': case 'scale': return rows('N',d);
    case 'q': case 'k': case 'v': return rows('N',h*128);
    case 'qnorm': case 'knorm': return wan ? rows('N',d) : heads('N',h);
    case 'qheads': case 'kheads': case 'vheads': case 'qrope': case 'krope':
    case 'qPacked': case 'context': case 'crossq': case 'crosscontext': return heads('N',h);
    case 'kPacked':case 'vPacked':return heads('M',h);
    case 'crossk': case 'crossv': return heads(512,h);
    case 'scores': case 'scaled': case 'prob': return weights(h,wan?'M':'N');
    case 'crossscores': case 'crossscaled': case 'crossprob': return weights(h,512);
    case 'up': case 'act': case 'silu': case 'glu': return rows('N',f);
    case 'vhead': return rows('N',wan?64:96);
    case 'ahead': return rows('N',32);
    case 'vout': return wan?stateV(true):rows('R+V',96);
    case 'unpack': return grid(24);
    case 'videoIn': return rows('B+5',2048);
    case 'pixels': return grid(3,'₀');
    case 'rgb': return grid(3,'₀');
    case 'mono': return audio('U',32);
    case 'audioIn': return audio('U',1024);
    case 'wave': return block('audio',[['批中声道',2],['单声道',1],['采样点','800U']],1);
    case 'stereo':return block('audio',[['批次',1],['声道',2],['采样点','800U']],2);
    case 'sampleRate':return control('采样率 32 kHz',[['采样率',32000]]);
    case 'delivery':return {...bundle(n.reads.map(from=>outputPort(tree,from,id))),label:'视频 · 双声道 · 采样率'};
    default: throw Error('缺少张量规格 '+id);
  }
}

// Expected operands are derived from the receiving map. A flattened feature
// and a matrix of heads are deliberately different, even at equal volume.
function required(tree,from,to) {
  const {hidden:d,heads:h,ffnWidth:f}=tree.spec;
  const wan=tree.model==='wan';
  const n=tree.records.get(to);
  const hidden = () => rows('N',d);
  if (from==='tokenize') return control('',[[to==='t50'?'词号':'有效位','S']]);
  if (from==='t5Lengths') return control('',[['样本','1']]);
  if (from==='visionMap') return control('',[['行','P'],['头内',72]]);
  if (from==='languageMap') return control('',[['行','C'],['头内',128]]);
  if (from==='vaeStats') return control('',[['通道',to==='vae0'?3:24]]);
  if (from==='videoAngles') return block('phase',[['函数',2],['行','B+5'],['旋转',48]],48);
  if (from==='freqs') return block('phase',[['位置','Lθ'],['复数对',64]],64);
  if (from==='validLength') return control('',[['样本','1']]);
  if (from==='patchConv') return grid(5120,'/2');
  if (from==='patchRows') return rows('M',5120);
  if (n.jump?.unit==='layer' && !['position','poswave','adaIndex','text','mod'].includes(from)) return hidden();
  if (n.unit) {
    const {stack,index,row}=n.unit;
    if (stack==='vision') return rows('P',1152);
    if (stack==='language') return rows('C',5120);
    if (stack==='refine') return rows('C',d);
    if (stack==='decoder') return rows('B+5',2048);
    if (stack==='t5' && index) return rows('S',4096);
    if (stack==='amp') {
      let length=1;
      for(let i=0;i<index;i++) length*=tree.records.get('amp'+i).unit.row.rate;
      return audio(index?length+'U':'U',row.channels[0]);
    }
    if (stack==='vae'||stack==='decode') {
      const channels=row.channels[0];
      if (!index) return grid(channels,stack==='decode'?'':wan?'₀':'₀ᵣ');
      const prev=stackOutput(tree,tree.records.get(stack+(index-1)));
      return block('grid',[['通道',channels],...prev.axes.slice(1)],channels);
    }
  }
  switch(to) {
    case 'patchConv': if (from==='concat') return grid(36); break;
    case 'patch':
      if (from==='refined') return rows('C',d);
      if (from==='video') return rows('R+V',d);
      if (from==='audio') return rows('A',d);
      break;
    case 'conditioning': return grid(from==='mask'?4:16);
    case 'concat': return grid(from==='conditioning'?20:16);
    case 'videoIn': return grid(24);
    case 'audioIn': return audio('U',32);
    case 'reference': return grid(24,'ᵣ');
    case 'video': return rows(from==='reference'?'R':'V',96);
    case 'audio': case 'mono': return stateA();
    case 'embed': return rows('C',5120);
    case 'padText': return rows('L',4096);
    case 'textUp': if (from==='padText') return rows(512,4096); break;
    case 'text': case 'crossk': case 'crossv': return rows(512,d);
    case 'mod': return rows(wan?'N':'I',d);
    case 'scale': case 'params':
      if (!wan && from==='mod') return rows('I',2688);
      if (!wan && from==='time') throw Error('输出头必须取共享嵌入');
      if (from==='final' || from==='time') return hidden();
      break;
    case 'residual': case 'norm': case 'q': case 'k': case 'v':
    case 'afterSelf': case 'ln3': case 'crossq': case 'afterCross':
    case 'norm2': case 'up': case 'glu': case 'afterFFN': case 'final':
    case 'vhead': case 'ahead': return hidden();
    case 'conditioned': case 'gate': case 'affine': case 'ffgate':
      if (!['params','adaIndex'].includes(from)) return hidden();
      break;
    case 'qheads': case 'kheads': case 'vheads': return rows('N',h*128);
    case 'qnorm': case 'knorm': return wan?hidden():heads('N',h);
    case 'qrope': case 'krope': if (!['position','poswave'].includes(from)) return heads('N',h); break;
    case 'qPacked':case 'kPacked':case 'vPacked':return heads('N',h);
    case 'scores': return heads(from==='kPacked'?'M':'N',h);
    case 'out': case 'crossout': return heads('N',h);
    case 'crossscores': return heads(from==='crossk'?512:'N',h);
    case 'scaled': case 'prob': return weights(h,wan?'M':'N');
    case 'crossscaled': case 'crossprob': return weights(h,512);
    case 'context': return from==='prob'?weights(h,wan?'M':'N'):heads(wan?'M':'N',h);
    case 'crosscontext': return from==='crossprob'?weights(h,512):heads(512,h);
    case 'act': case 'down': case 'silu': return rows('N',f);
    case 'vout': if(from==='vhead') return rows('N',wan?64:96); break;
    case 'aout': if(from==='ahead') return rows('N',32); break;
    case 'targetV': if(from==='vout') return rows('R+V',96); break;
    case 'unpack': case 'nextV': if (from!=='grid') return stateV(wan); break;
    case 'stereo':return block('audio',[['批中声道',2],['单声道',1],['采样点','800U']],1);
    case 'nextA': if (from!=='grid') return stateA(); break;
  }
  return null;
}

export function readPort(tree,from,to,actual=outputPort(tree,from,to)) {
  if (!tree.records.get(to)?.reads?.includes(from)) throw Error('未声明读取 '+from+' → '+to);
  const expected=required(tree,from,to);
  if (expected && expected.key!==actual.key) throw Error('张量轴不匹配 '+from+' → '+to+' · '+actual.label+' / '+expected.label);
  return actual;
}

// A collapsed link may carry multiple tensors, or fan a single tensor out
// to several internal readers. Only the first case merits a bundle glyph.
export function wirePort(tree,link) {
  const seen=new Map();
  for (const [a,b] of link.reads) {
    const spec=readPort(tree,a,b);
    seen.set(a+'@'+spec.key,spec);
  }
  const specs=[...seen.values()];
  return { id:[...seen.keys()].sort().join(';'), spec:specs.length===1 ? specs[0] : bundle(specs) };
}
