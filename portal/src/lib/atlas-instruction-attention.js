function rotate(wan,tag,shape,[x,table,frequencies],p) {
  if (wan) {
    const parts=p('split','按三轴切分频率表',p.tensor('22 + 21 + 21',64,'phase'),'wm:43',frequencies,'前 22 对用于时间，另两组各 21 对用于空间。',{param:'freqs'});
    const host=p('move','读取主机网格列表','grid_sizes.tolist()','wm:47',table,'按样本遍历，列表交给主机端循环。');
    const grid=p('index','求有效行数','T × H × W','wm:48',host);
    const slice=p('index','截取有效行',p.heads('有效行',40),'wm:51',[x,grid]);
    const pair=p('cast','升至双精度','FP64 · 每头 128 维','wm:51',slice);
    p('view','相邻通道两两分组',p.like('40 × 64 × 2',pair),'wm:51-52',pair);
    const complex=p('view','视为复数',p.tensor('40 × 64 复数',40*64,'complex'),'wm:51-52',null,'每个复数包含一对实数。刻度按复数元素计数，底层实数总量不变。');
    const phase=['时间','高度','宽度'].map((name,i)=>{
      const count=i?21:22, code='wm:'+(54+i), lane=i-1;
      p('index','截取'+name+'行',p.tensor('每行 '+count+' 对',count,'phase'),code,[parts,host],'',{lane});
      p('view','补齐其余两轴',p.like('增加两个单例轴'),code,null,'',{lane});
      return p('view','广播'+name+'频率',p.like('T × H × W × '+count),code,null,'expand 沿其他轴共享频率，不要求复制。',{lane});
    });
    p('join','拼合三轴相位',p.tensor('T × H × W × 64',64,'phase'),'wm:53-58',phase);
    const joined=p('view','合并网格轴',p.tensor('有效行 × 1 × 64',64,'phase'),'wm:58');
    const turn=p('compute','复数乘法',p.like(tag+' · exp(iθ)',complex),'wm:61',[complex,joined]);
    p('view','还原实数对',p.tensor('40 × 64 × 2',5120,'heads'),'wm:61',turn);
    const real=p('view','合并实虚轴',p.heads('有效行',40),'wm:61');
    const suffix=p('index','取原补齐行',p.heads('补齐行',40),'wm:62',[x,grid]);
    const tails=p('join','接回补齐行',shape,'wm:62',[real,suffix]);
    const sample=p('state','追加本样本引用',shape,'wm:65',tails);
    const stacked=p('join','逐样本堆叠',shape,'wm:66',sample);
    p('cast','转回单精度','FP32','wm:66',stacked);
    return;
  }
  const rot=p('split','取旋转片段',p.heads('N',56,96),'hm:65-66',x);
  const keep=p('state','保留尾部',p.heads('N',56,32),'hm:67',x);
  const cos=p('cast','余弦对齐精度',p.tensor('N × 1 × 96',96,'phase'),'hm:69',[table,x]);
  const sin=p('cast','正弦对齐精度',p.tensor('N × 1 × 96',96,'phase'),'hm:70',[table,x]);
  const halves=p('split','对半拆分',p.like('每头 48 + 48',rot),'hm:71',rot);
  const permute=p('join','取负并换序',p.like('[−x₂, x₁]',rot),'hm:72',halves);
  const left=p('compute','余弦项',p.like('x ⊙ cos θ',rot),'hm:73',[rot,cos]);
  const right=p('compute','正弦项',p.like('[−x₂, x₁] ⊙ sin θ',rot),'hm:73',[permute,sin]);
  const sum=p('join','合并旋转项',p.heads('N',56,96),'hm:73',[left,right]);
  const out=p('join','接回尾部',shape,'hm:74',[sum,keep]);
  p('move','请求连续布局',shape,'hm:74',out,'已有连续布局时可返回原张量。');
}

function dispatch({wan,n,shape,inputs,variant,put:p,site}) {
  const cross=site.key==='crossAttend';
  const prefix=cross?'cross':'';
  const video=wan&&!cross;
  const v=video?p.input('vheads','vPacked'):p.input(cross?'crossv':'vheads',prefix+'context');
  const q=inputs[0], k=video?p.input('krope','kPacked'):inputs[1];
  const valid=video?p.input('validLength','kPacked'):null;
  let output;
  const value=p.value(prefix+'context');
  if(wan) {
    const meta=p('read','记住输出规格','批次 · 查询长 · 类型','wattention:53-57',[q,k],'限制每头宽度和设备，返回时恢复查询的输入类型。');
    const flatQ=p('view','展平批次与查询',p.heads('ΣN',40,128),'wattention:63-64',q);
    const lowQ=p('cast','按需转半精度','Q · FP16 或 BF16','wattention:59-64',flatQ);
    const lengthsQ=p('move','建立查询长度表','int32 → Q 所在设备','wattention:65-67',meta,'non_blocking 只描述提交选项，无法据此判定实际重叠时长。');
    if (video) p.bindOutput('qPacked',lowQ);
    const packed=[];
    for (const [i,x] of [k,v].entries()) {
      const name=i?'V':'K';
      const owner=i?'vPacked':'kPacked';
      if (video) p.within(owner);
      const line=cross?(i?'wattention:74':'wattention:73'):(i?'wattention:80':'wattention:79');
      const a=cross?p('view','展平文字 '+name,p.heads('Σ512',40),line,x) :
        p('index','截取有效 '+name,p.heads('M',40),line,[x,valid],'逐个样本取前 M 行，保持原顺序。');
      const b=cross?a:p('join','拼合 '+name+' 行',p.heads('ΣM',40,128),line,a);
      packed.push(p('cast',name+' 半精度检查','FP16 或 BF16',line,b,'已有受支持的低精度时沿用原值。'));
      if (video) p.bindOutput(owner);
    }
    if (video) p.within('scores');
    const lengthsK=cross?p('move','建立文字长度表','每样本 512','wattention:75-77',meta):valid;
    const qcast=p('cast','Q 对齐 V 类型',p.like('Q → dtype(V)',lowQ),'wattention:82',[lowQ,packed[1]]);
    const kcast=p('cast','K 对齐 V 类型',p.like('K → dtype(V)',packed[0]),'wattention:83',[...packed]);
    const fa2=variant==='fa2';
    const offsets=(name,lengths,line)=>{
      p('join',name+' 长度前置零','批次 + 1',line,lengths);
      p('index','累计'+name+'起点','前缀和 · int32',line);
      return p('move','对齐查询设备','non_blocking',line,null,'提交时允许异步，实际传输和重叠取决于来源、设备及执行环境。');
    };
    const cq=offsets('查询',lengthsQ,fa2?'wattention:117-118':'wattention:100-101');
    const ck=offsets('键值',lengthsK,fa2?'wattention:119-120':'wattention:102-103');
    const kernel=p('call','变长注意力',p.tensor(fa2?'FlashAttention 2':'FlashAttention 3',5120,'heads'),fa2?'wattention:111-127':'wattention:94-110',[qcast,kcast,packed[1],cq,ck],
      '逻辑上的 QKᵀ、缩放、softmax 和 PV 属于一次后端调用。可用版本和请求参数决定分支。这里不假定会写出分数整表。');
    p.within(prefix+'context');
    const unfolded=p('view','撤销查询展平',value,fa2?'wattention:127':'wattention:110',kernel);
    output=p('cast','恢复查询类型',value,'wattention:130',[unfolded,meta]);
    for(const id of ['scores','scaled','prob']) p.bindOutput(prefix+id,kernel);
  } else {
    output=p('call','联合注意力分发',value,'hm:199-208',[q,k,v],
      '完整请求为一份非因果文档。QKᵀ、缩放、softmax、PV 在数学层分开，源码仅有一次后端分发，实际内核由后端决定。');
    for(const id of ['scores','scaled','prob']) p.bindOutput(id,output);
  }
  p.bindOutput(prefix+'context',output);
}

export function attentionInstructions(ctx) {
  const {tree,wan,n,shape,inputs,variant,put:p,site}=ctx;
  const id=n.id;
  if (site.key==='attend'||site.key==='crossAttend') return dispatch(ctx);
  if(!wan && id==='q' && variant==='fused') {
    const joined=p('compute','联合投影','5376 → 21504','hm:176-177',inputs,'仅在 fused_projections 成立时启用。三份参数沿输出轴合并。',{param:'attn.to_qkv.weight',lane:0,width:21504});
    for (const [i,key] of ['q','k','v'].entries()) {
      p.fork('取出 '+key.toUpperCase(),p.rows('N',7168),'hm:177',joined,'一次 chunk 返回三份结果。',i-1,i>0);
      p.bindOutput(key);
    }
    return;
  }
  const cross=id.startsWith('cross');
  const key=cross?id[5]:id[0];
  const tag=key.toUpperCase();
  const i='qkv'.indexOf(key);
  const src=wan?'wm:'+((cross?170:138)+i):'hm:'+(179+i);
  if (id.endsWith('rope')) return rotate(wan,tag,shape,inputs,p);
  const width=tree.spec.heads*128;
  const first=cross&&key!=='q'?'512':'N';
  const projected=p.rows(first,width);
  let x=inputs[0];
  if (cross||id.length===1) {
    const linear=wan?(cross?'cross_attn.':'self_attn.')+key:'attn.to_'+key;
    x=p('compute',tag+' 线性投影',projected,src,x,
      (cross?'查询读视频，键和值读文字。':'本层各行共用 '+tag+' 投影。')+'Q、K、V 三组参数相互独立。',{param:linear+'.weight',width});
    if (!cross) return;
  }
  if ((cross && key!=='v')||id.endsWith('norm')) {
    if (!wan) return p('compute',tag+' 逐头 RMSNorm',shape,'hm:'+(key==='q'?189:190),x,'每个头沿 128 维计算自己的均方根。',{param:'attn.norm_'+key+'.weight'});
    const fp=p('cast',tag+' 转单精度',p.tensor('FP32 · '+projected.label,width),'wm:82',x);
    const moment=p('compute','平方取均值','沿 5120 维','wm:85',fp);
    const inv=p('compute','稳定化与开方','rsqrt(m + ε)','wm:85',moment);
    const scaled=p('compute','缩放整行',projected,'wm:85',[fp,inv]);
    const cast=p('cast','恢复输入类型',projected,'wm:82',[scaled,x]);
    x=p('compute','乘通道增益',projected,'wm:82',cast,'增益在恢复原精度后使用。',{param:'norm_'+key+'.weight'});
    if (!cross) return;
  }
  p('view',tag+' 拆头',shape,wan?src:'hm:'+(185+i),x,
    wan?'末轴拆为头和头内通道。view 要求原布局满足步幅约束。':'unflatten 在本地分片上推断头数，图中标全局规格。');
}
