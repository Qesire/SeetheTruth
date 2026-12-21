function t5Norm(p,x,tag) {
  const z=p('cast',tag+' · 转单精度','FP32','wt5:62',x);
  const r=p('compute','均方加 ε 再开方取倒数','每行 1 个系数','wt5:62-63',z);
  p('compute','逐行缩放',p.rows('S',4096),'wt5:62-63',[x,r]);
  p('cast','匹配权重精度','FP16 或 BF16','wt5:64-65',null,'半精度权重才转换。',{conditional:true});
  return p('compute','逐通道乘权重',p.rows('S',4096),'wt5:66');
}

export function t5Instructions({n,inputs,put:p,shape}) {
  const [x]=inputs;
  switch(n.unit.row.kind) {
    case 'embedding': {
      p('read','按词号查嵌入表',shape,'wt5:304',x);
      return p('call','经过 Dropout',shape,'wt5:305',null,'构造时已切换为 eval，丢弃层为恒等路径。');
    }
    case 'norm':
      t5Norm(p,x,'末端');
      return p('call','经过 Dropout',shape,'wt5:311',null,'推理保持原值。');
    case 'slice': {
      const length=p('read','取已保存长度','L','wt5:511-513',inputs[1]);
      p('index','按样本截取有效行',shape,'wt5:513',[x,length]);
      return p('move','按设备策略交付',shape,'wpipe:306-312',null,'在 CPU 编码时移动结果。若先在执行设备编码且要求卸载，则将编码器权重移回主机。',{conditional:true});
    }
  }
  // UMT5-XXL: shared_pos=False. Each block runs this ahead of norm1.
  p('index','取键位与查询位之差','S × S','wt5:237-238',x);
  p('index','按方向与距离分桶','32 个桶','wt5:239-240');
  p('read','查本层位置偏置',p.tensor('S × S × 64',null,'pairs'),'wt5:240');
  p('view','头轴置前',p.tensor('64 × S × S',null,'pairs'),'wt5:241-242');
  const pos=p('move','请求连续布局',p.tensor('64 × S × S',null,'pairs'),'wt5:243');
  const z=t5Norm(p,x,'注意力');
  const [q,k,v]=['Q','K','V'].map((tag,i)=>{
    const ref='wt5:'+(97+i), lane=i-1;
    p('compute',tag+' 线性投影',p.rows('S',4096),ref,z,'',{lane});
    return p('view',tag+' 拆头',p.heads('S',64,64),ref,null,'',{lane});
  });
  const zeros=p('write','分配零偏置',p.tensor('64 × S × S',null,'pairs'),'wt5:102',[q,k]);
  const bias=p('join','加相对位置偏置',p.tensor('64 × S × S',null,'pairs'),'wt5:103-104',[zeros,pos]);
  const mask=p('view','扩展已保存掩码','1 × 1 × S','wt5:105-108',inputs[1],'读取分词时生成的同一张掩码。');
  const masked=p('write','无效列填类型最小值',p.tensor('64 × S × S',null,'pairs'),'wt5:109',[bias,mask]);
  const logits=p('compute','按头做内积',p.tensor('Q Kᵀ',null,'pairs'),'wt5:112',[q,k],'这里没有额外的 1/√d 缩放。');
  const shifted=p('join','加上遮罩偏置',p.tensor('64 × S × S',null,'pairs'),'wt5:112',[logits,masked]);
  p('cast','分数转单精度','FP32','wt5:113',shifted);
  const prob=p('compute','沿键位置做 softmax',p.tensor('64 × S × S',null,'pairs'),'wt5:113');
  const weights=p('cast','恢复分数精度',p.tensor('dtype(分数)',null,'pairs'),'wt5:113',[prob,shifted]);
  p('compute','按权重读取 V',p.heads('S',64,64),'wt5:114',[weights,v]);
  p('view','合并注意力头',shape,'wt5:117');
  p('compute','注意力输出投影',shape,'wt5:118');
  const out=p('call','经过 Dropout',shape,'wt5:119');
  p('join','第一次残差相加',shape,'wt5:173',[x,out]);
  const h=p('guard','检查半精度溢出',shape,'wt5:173');
  const a=t5Norm(p,h,'前馈');
  const u=p('compute','值支路投影',p.rows('S',10240),'wt5:137',a,'',{lane:-1});
  p('compute','门支路投影',p.rows('S',10240),'wt5:131',a,'',{lane:1});
  const gate=p('compute','门支路 GELU',p.like('tanh 近似'),'wt5:48-50',null,'',{lane:1});
  p('join','值与门逐位相乘',p.rows('S',10240),'wt5:137',[u,gate]);
  p('call','经过 Dropout',p.rows('S',10240),'wt5:138');
  p('compute','投回残差宽度',shape,'wt5:139');
  const update=p('call','经过 Dropout',shape,'wt5:140');
  p('join','第二次残差相加',shape,'wt5:174',[h,update]);
  return p('guard','检查半精度溢出',shape,'wt5:174');
}

// The retained slice must come from the input, before the old slot is
// overwritten. A clone for the next iteration is distinct from the convolution.
function cachedConv(p,x,a,b,mode,later) {
  const start={res:206,vae0:320,vae17:352,decode2:426,decode23:458}[mode];
  const src=(i,j)=>'wv:'+(start+i)+(j===undefined?'':'-'+(start+j));
  const side={lane:1}, optional={lane:1,conditional:true};
  const slot=p('read','取得缓存槽号','当前卷积位置',src(0),[],'每片从第一个槽重新计数，每个卷积有自己的历史。',side);
  p('index','截取当前输入尾帧',p.channels('至多 2 帧',a),src(1),x,'读取卷积前的输入。',side);
  let tail=p('move','复制当前输入尾帧',p.like('clone'),src(1),null,'保存独立副本供下一片使用。',side);
  let h=x;
  if (later) {
    const old=p('read','读取上一片的历史',p.channels('旧槽 · 至多 2 帧',a),src(2,9),slot,'旧值在卷积完成前仍须可用。',{lane:1,history:'read'});
    p('index','短片取历史末帧',p.channels('末帧 · 恢复时间轴',a),src(4,7),old,'当前片不足两帧时执行。',optional);
    const prev=p('move','匹配缓存设备',p.like('按需转换'),src(5,6),null,'',optional);
    tail=p('join','短片借上一片末帧',p.channels('准备下一版缓存',a),src(4,8),[prev,tail],'足两帧时直接保留当前尾部。',optional);
    const past=p('move','历史匹配输入设备',p.channels('按需转换',a),'wv:30-31',[old,x]);
    h=p('join','历史接在当前片前',p.channels('沿时间轴',a),'wv:32-33',[past,x]);
  }
  p('write','补足因果边界',p.channels('仅在时间左侧补帧',a),'wv:29-34',h,'已有历史的长度从时间填充量中扣除，空间两侧另行填充。');
  const y=p('compute','因果三维卷积',p.channels(a+' → '+b,b),'wv:36',null,'调用位置见 '+src(9)+'。');
  p('state','覆盖缓存槽',p.channels('供下一片读取',a),src(10),[tail,slot],'卷积返回后才写入。保存的是输入尾部，旧槽不再供本次卷积使用。',{history:'write',note:'跨片保存，整次编解码结束后清空',lane:1});
  p('index','推进缓存槽号','槽号 + 1',src(11),slot,'下一次卷积使用独立的槽号。',{note:'本片结束后重置槽号',lane:1});
  return y;
}

function resample({n,inputs,put:p,variant,shape}) {
  const up=n.unit.stack==='decode', later=variant!=='normal';
  const temporal=['vae6','vae9','decode9','decode13'].includes(n.id);
  const [a,b]=n.unit.row.channels;
  const volume=label=>p.channels(label,a);
  let [x]=inputs;
  if (up && temporal) {
    const rep=variant==='next';
    const slot=p('read','检查时间缓存槽',later?(rep?'上片留下 Rep':'已有前片'):'空槽','wv:103-106',[],'',{lane:1,history:rep?'read':undefined});
    if (!later) {
      p('state','写入首片标记','Rep · 槽号 + 1','wv:107-108',slot,'首次跳过时间卷积，只做空间上采样。',{note:'下一片读取 Rep',lane:1,history:'write'});
    } else {
      const tail=p('move','复制输入尾部',volume('至多 2 帧'),'wv:111',x,'',{lane:1});
      const optional={lane:1,conditional:true};
      let history,fill;
      if (rep) {
        const zeros=p('write','短片生成零帧',volume('zeros_like'),'wv:120-123',tail,'第二片读到标记，还没有历史张量。',optional);
        fill=p('move','零帧匹配设备',volume('按需转换'),'wv:123',zeros,'',optional);
      } else {
        history=p('read','读取旧槽张量',volume('上一片输入尾部'),'wv:112-117',slot,'',{lane:1,history:'read'});
        const prev=p('index','取末帧并恢复时间轴',volume('仅 1 帧'),'wv:115-116',history,'',optional);
        fill=p('move','末帧匹配缓存设备',volume('按需转换'),'wv:116-117',prev,'',optional);
      }
      const cache=p('join','补齐待存历史',volume(rep?'零帧与当前尾部':'旧末帧与当前尾部'),rep?'wv:122-126':'wv:115-119',[fill,tail],'输入不足两帧时执行。',optional);
      let state=x;
      if (!rep) {
        const prev=p('move','历史匹配输入设备',volume('按需转换'),'wv:30-31',[history,x]);
        state=p('join','接入旧槽',volume('旧帧在前'),'wv:32-33',[prev,x]);
      }
      const pad=p('write','补足时间左边界',volume(rep?'首次时间卷积':'扣除已有历史'),'wv:34',state);
      const h=p('compute','时间卷积',p.channels(a+' → '+(2*a),2*a),rep?'wv:127-128':'wv:130',[pad,slot],rep?'读到 Rep，本次卷积不传历史。':'卷积沿时间轴读取旧槽和本片。');
      p('state','替换历史并推进槽号',volume('槽号 + 1'),'wv:131-132',[slot,cache],'',{lane:1,note:'保留至下一片',history:'write'});
      p('view','分出两组通道',volume('2 × C × t'),'wv:134',h);
      p('join','两组交替堆叠',volume('C × t × 2'),'wv:135-136');
      x=p('view','合并相邻时刻',volume('C × 2t'),'wv:137-138');
    }
  }
  p('view','时间轴并入批次',volume('(b×t) × C × h × w'),'wv:139',x);
  if (up) {
    p('cast','插值前转单精度','FP32','wv:63');
    p('compute','最近邻精确插值',volume('空间各 × 2'),'wv:76-83');
    p('cast','恢复插值前精度','与输入同型','wv:63');
    p('compute','空间卷积减半通道',p.channels(a+' → '+b,b),'wv:76-83');
  } else {
    p('write','右侧和下侧补零',volume('各 1 像素'),'wv:87-94');
    p('compute','二维步幅卷积',p.channels('空间各 ÷ 2',b),'wv:87-94');
  }
  const plane=p('view','恢复时间轴',up||!temporal?shape:p.channels('时间轴未降采样',b),'wv:141');
  if (up||!temporal) return plane;
  const slot=p('read','检查时间缓存槽',later?'已有前片':'空槽','wv:143-146',[],'',{lane:1});
  if (!later) {
    p('state','复制首片并存入槽',p.channels('槽号 + 1',b),'wv:147-148',[plane,slot],'第一片保留原时间长度。',{lane:1,note:'供下一片读取',history:'write'});
    return plane;
  }
  const tail=p('move','复制末帧',p.channels('仅 1 帧',b),'wv:151',plane,'',{lane:1});
  const old=p('read','读取上一片末帧',p.channels('上片末帧',b),'wv:157',slot,'',{lane:1,history:'read'});
  p('join','前接上一片末帧',p.channels('沿时间轴',b),'wv:156-157',[old,plane]);
  const y=p('compute','时间步幅卷积',shape,'wv:156-157');
  p('state','替换历史并推进槽号',p.channels('槽号 + 1',b),'wv:158-159',[slot,tail],'',{lane:1,note:'供下一片读取',history:'write'});
  return y;
}

export function wanVaeInstructions(ctx) {
  const {n,inputs,put:p,variant,shape}=ctx;
  const {row,stack}=n.unit, [a,b]=row.channels;
  const later=variant==='later', enc=stack==='vae';
  let [x]=inputs;
  switch(row.kind) {
    case 'conv': {
      if (n.id==='vae18') {
        p('join','按先后拼接编码片',p.channels('沿时间轴',a),'wv:522-534',x,'首片为一帧，后续每四帧运行一遍编码器。');
        return p('compute','桥接卷积',shape,'wv:535');
      }
      if (n.id==='decode1') return p('compute','解码桥接卷积',shape,'wv:552-553',x);
      if (n.id==='vae0'||n.id==='decode2') {
        if (enc && !later) {
          x=p('view','增加批次轴',p.channels('单个视频',a),'wv:651-653',x);
          p('state','清空编码缓存','轮首 · 空槽','wv:516-517',[],'',{lane:1,note:'不沿用上一次请求的缓存'});
          p('index','计算片数','1 + ⌊(F − 1) / 4⌋','wv:519-520',x,'',{note:'决定编码器循环次数'});
        }
        p('index','重置本片槽号','从槽 0 开始',enc?'wv:522-523':'wv:554-555',[],
          '只重置访问指针，缓存内容跨片保留。',{lane:1,note:'各卷积按顺序取用'});
        x=p('view',enc?(later?'切出后续四帧':'切出首帧'):'切出一个潜帧',p.channels(enc?(later?'4 帧':'1 帧'):'1 潜帧',a),
          enc?(later?'wv:529-533':'wv:524-528'):'wv:556-565',x);
      }
      p.bindOutput(n.id,cachedConv(p,x,a,b,n.id,later));
      return;
    }
    case 'residual': {
      const skip=p(a===b?'state':'compute',a===b?'保留恒等旁路':'旁路逐点投影',p.channels(a+' → '+b,b),'wv:199-203',x,
        '先执行 shortcut，结果等主路两次卷积后再读。',{lane:-1});
      for (let i=0;i<2;i++) {
        p('compute','通道 RMS 归一化',p.channels((i?b:a)+' 通道',i?b:a),'wv:51-54',x);
        x=p('compute','SiLU 激活',p.like((i?b:a)+' 通道'),i?'wv:197':'wv:195');
        if (i) x=p('call','经过 Dropout',p.like('推理恒等路径'),'wv:197');
        x=cachedConv(p,x,i?b:a,b,'res',later);
      }
      return p('join','合并旁路',shape,'wv:220',[x,skip]);
    }
    case 'resample': p.bindOutput(n.id,resample(ctx)); return;
    case 'spatial_attention': {
      const skip=p('state','保留输入引用',shape,'wv:240-241',x,'',{lane:-1});
      p('view','每帧单独成批',p.channels('(b×t) × C × h × w',a),'wv:243',x);
      p('compute','沿通道归一化',p.channels(a+' 通道',a),'wv:244');
      p('compute','联合投影',p.channels((3*a)+' 通道',3*a),'wv:246');
      p('view','展开空间并换轴',p.tensor('1 × hw × '+(3*a),3*a,'heads'),'wv:246-248');
      const z=p('move','请求连续布局',p.tensor('1 × hw × '+(3*a),3*a,'heads'),'wv:248');
      const parts=['Q','K','V'].map((name,i)=>p.fork('拆出 '+name,p.tensor('1 × hw × '+a,a,'heads'),'wv:248-249',z,'沿末轴一次三分。',i-1,i>0));
      p('call','单头空间注意力',p.tensor('1 × hw × '+a,a,'heads'),'wv:252-255',parts);
      p('view','移除头轴并复原空间',p.channels(a+' × h × w',a),'wv:257');
      p('compute','逐点输出投影',p.channels(a+' × h × w',a),'wv:260');
      const h=p('view','还原时间轴',shape,'wv:261');
      return p('join','加回输入',shape,'wv:262',[h,skip]);
    }
    case 'norm': return p('compute','沿通道做 RMS 归一化',shape,'wv:51-54',x);
    case 'activation':return p('compute','SiLU 激活',shape,enc?'wv:315':'wv:420',x);
    case 'split': {
      const mu=p.fork('保留均值',shape,'wv:535',x,'此编码路径不从后验随机抽样。',-1);
      p('split','分出对数方差',shape,'wv:535',x,'声明后不再读取。',{lane:1,parallel:true,note:'未进入返回值'});
      p.bindOutput(n.id,mu);return;
    }
    case 'normalize': {
      const stat=p('view','广播潜变量统计量',p.tensor('每通道均值和逆标准差',a,'bank'),'wv:536-540',[]);
      const z=p('compute','按通道归一化',shape,'wv:536-540',[x,stat]);
      p('state','清空编码缓存','所有片已完成','wv:541',[], '解除对历史切片的引用。',{note:'缓存生命周期终点'});
      p('cast','返回单精度','FP32','wv:653',z);
      return p('view','移除单例批次轴',shape,'wv:653');
    }
    case 'denormalize': {
      p('move','按需卸载两套专家','执行设备 → CPU','wpipe:415-418',[],'卸载策略启用时在 VAE 解码前执行。',{conditional:true,note:'解除专家驻留'});
      const z=p('view','增加批次轴',p.channels('单个潜视频',a),'wv:658-661',x);
      p('state','清空解码缓存','轮首 · 空槽','wv:545',[],'',{lane:1,note:'不沿用上一次解码的缓存'});
      const stat=p('view','广播潜变量统计量',p.tensor('均值和逆标准差',a,'bank'),'wv:547-551',[]);
      return p('compute','还原潜视频',shape,'wv:547-551',[z,stat]);
    }
    case 'clamp': {
      const merged=p('join','沿时间拼接各片',shape,'wv:554-566',x,'每次读一个潜帧，首片之后使用前片缓存。');
      p('state','清空解码缓存','末片已完成','wv:567',[],'后续请求重新从空槽开始。',{note:'缓存生命周期终点'});
      p('cast','转换为单精度','FP32','wv:661',merged);
      p('write','原位裁幅',p.channels('[−1, 1]',a),'wv:661');
      return p('view','移除单例批次轴',shape,'wv:661');
    }
    default: throw Error('没有登记 Wan VAE '+row.kind);
  }
}
