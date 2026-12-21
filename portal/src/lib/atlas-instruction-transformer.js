function visualAttention(p,x,variant,map) {
  p('compute','视觉联合投影',p.rows('P',3456),'qwen:192',x);
  p('view','拆出分量与头轴',p.tensor('P × 3 × 16 × 72',3456,'heads'),'qwen:192');
  const qkv=p('view','分量轴置前',p.tensor('3 × P × 16 × 72',3456,'heads'),'qwen:192');
  const parts=['Q','K','V'].map((tag,i)=>p.fork('取 '+tag,p.heads('P',16,72),'qwen:192',qkv,'同一次 unbind。',i-1,i>0));
  for (let i=0;i<2;i++) parts[i]=p('cast',(i?'K':'Q')+' 转单精度','FP32','qwen:121',parts[i],'',{lane:i-1});
  const phases=p('cast','展开视觉旋转表',p.tensor('2 × P × 1 × 72',72,'phase'),'qwen:122',map,'把余弦和正弦按头轴扩一维，转成 FP32。');
  for(let i=0;i<2;i++) parts[i]=p('compute','旋转 '+(i?'K':'Q'),p.heads('P',16,72),'qwen:'+(123+i),[parts[i],phases],'',{lane:i-1});
  for(let i=0;i<2;i++) parts[i]=p('cast','恢复 '+(i?'K':'Q')+' 精度','原输入精度','qwen:'+(125+i),parts[i],'',{lane:i-1});
  const heads=parts.map((h,i)=>p('view','将 '+'QKV'[i]+' 头轴置前',p.tensor('1 × 16 × P × 72',1152,'heads'),'qwen:'+(197+i),h,'',{lane:i-1}));
  const select=p('guard','选择视觉注意力后端',variant==='fa2'?'FA2':'按序列分段','qwen:201-205',[]);
  if (variant==='fa2') {
    const max=p('index','从累计长度取最大值','max(Δoffset)','qwen:207',[map,select]);
    p('call','变长视觉注意力',p.heads('P',16,72),'qwen:208-222',[...heads,max]);
  } else {
    const lengths=p('compute','相邻行界相减','逐段长度','qwen:225',[map,select]);
    const segments=heads.map((z,i)=>{
      const host=p('move','读取分段长度','主机列表','qwen:227',lengths,'每处理一份 Q、K 或 V 都会调用 tolist。',{lane:i-1});
      return p('split','按长度切分 '+'QKV'[i],p.like('按帧或图片分段',z),'qwen:226-228',[z,host],'',{lane:i-1});
    });
    p('call','依次计算各段注意力',p.like('段内非因果',segments[0]),'qwen:230-243',segments,'每个分段调用一次所选后端。');
    p('join','按行合并各段',p.heads('P',16,72),'qwen:244');
  }
  p('view','合并各头',p.rows('P',1152),'qwen:246');
  p('move','请求连续布局',p.rows('P',1152),'qwen:246');
  return p('compute','视觉输出投影',p.rows('P',1152),'qwen:247');
}

function languageAttention(p,x,map) {
  const parts=['Q','K','V'].map((tag,i)=>{
    const ref='qwen:'+(428+i), lane=i-1;
    const w=i?8:64;
    p('compute',tag+' 线性投影',p.rows('C',128*w),ref,x,'',{lane});
    p('view',tag+' 拆头',p.heads('C',w),ref,null,'',{lane});
    if (i<2) p('compute',tag+' 逐头 RMSNorm',p.like('每头 128 维'),ref,null,'沿最后一轴升至 FP32 求均方，再恢复输入精度并乘权重。',{lane});
    return p('view',tag+' 头轴置前',p.tensor(w+' × C × 128',128*w,'heads'),ref,null,'',{lane});
  });
  const phases=p('view','旋转表扩轴',p.tensor('每表 1 × 1 × C × 128',128,'phase'),'qwen:378-379',map,'在语言栈开始时已计算。');
  for(let i=0;i<2;i++) parts[i]=p('compute','旋转 '+(i?'K':'Q'),p.like((i?8:64)+' × C × 128',parts[i]),'qwen:'+(380+i),[parts[i],phases],'',{lane:i-1});
  const noCache=p('guard','检查历史键值','use_cache = False','qwen:435-438',[],
    '本次图文编码未传历史，且在 encoders.py 第 95 行关闭了缓存。');
  const mask=p('read','取因果掩码和后端','8 组共享键值','qwen:440-449',[noCache,map]);
  p('call','分组查询注意力',p.heads('C',64,128),'qwen:444-453',[...parts,mask],'每 8 个查询头共享一组键和值，实际广播由后端处理。');
  p('view','合并各头',p.rows('C',8192),'qwen:455');
  p('move','请求连续布局',p.rows('C',8192),'qwen:455');
  return p('compute','语言输出投影',p.rows('C',5120),'qwen:456');
}

export function qwenInstructions({n,put:p,inputs,shape,variant}) {
  const {stack,index}=n.unit, vision=stack==='vision', [x]=inputs;
  const attn=vision?'qwen:267-273':'qwen:499-512';
  const ff=vision?'qwen:274':'qwen:515-518';
  const r=p('state','保留初始残差',shape,attn,x,'',{lane:-1});
  const z=p('compute',vision?'视觉 LayerNorm':'语言 RMSNorm',shape,vision?'qwen:268':'qwen:500',x);
  const a=vision?visualAttention(p,z,variant,inputs[1]):languageAttention(p,z,inputs[1]);
  const h=p('join','第一次残差相加',shape,attn,[r,a]);
  const y=p('compute',vision?'视觉 LayerNorm':'语言 RMSNorm',shape,ff,h);
  if (vision) {
    p('compute','扩展视觉特征',p.rows('P',4304),'qwen:56',y);
    p('compute','GELU 激活',p.rows('P',4304),'qwen:56');
  } else {
    p('compute','门投影',p.rows('C',25600),'qwen:472',y,'',{lane:-1});
    const gate=p('compute','SiLU 激活',p.rows('C',25600),'qwen:472',null,'',{lane:-1});
    const up=p('compute','值投影',p.rows('C',25600),'qwen:472',y,'',{lane:1});
    p('join','门值相乘',p.rows('C',25600),'qwen:472',[gate,up]);
  }
  const down=p('compute','投回残差宽度',shape,vision?'qwen:56':'qwen:472');
  const output=p('join','第二次残差相加',shape,ff,[h,down]);
  p.bindOutput(n.id,output);
  const tap=n.unit.row.deepstackTarget;
  if (vision && Number.isInteger(tap)) {
    p('view','合并相邻 2 × 2',p.rows('P/4',4608),'qwen:104',output,'DeepStack 分支先合并再归一化，主视觉栈保留原分辨率。',{lane:1});
    p('compute','合并后 LayerNorm',p.rows('P/4',4608),'qwen:104',null,'',{lane:1});
    p('compute','逐行投影',p.rows('P/4',4608),'qwen:105',null,'',{lane:1});
    p('compute','GELU 激活',p.rows('P/4',4608),'qwen:105',null,'',{lane:1});
    p('compute','投影到语言宽度',p.rows('P/4',5120),'qwen:105',null,'',{lane:1});
    p('state','保存深层视觉特征',p.rows('P/4',5120),'qwen:745-749',null,n.unit.row.note,{lane:1});
    p.branch('tap'+tap);
  } else if (!vision && index===49) {
    p('state','保留第 50 层结果',shape,'hen:91-99',output,
      '开启 output_hidden_states 后，保留图文第 50 层（源码索引 49）的输出。图文模型返回后再读取 hidden_states[50]。',{lane:1});
    p.branch('condition');
  }
}

function project(p,x,video,variant,map) {
  const dims=video?p.heads('B+5',32,64):p.heads('C',56,128);
  const width=video?p.rows('B+5',2048):p.rows('C',7168);
  let parts;
  if (video) {
    parts=['Q','K','V'].map((tag,i)=>{
      const ref='hv:'+(309+i);
      p('compute',tag+' 线性投影',width,ref,x,'',{lane:i-1});
      return p('view',tag+' 拆头',dims,ref,null,'',{lane:i-1});
    });
  } else {
    if (variant==='fused') {
      const triple=p('compute','联合 QKV 投影',p.rows('C',21504),'hm:177',x);
      parts=['Q','K','V'].map((tag,i)=>p.fork('拆出 '+tag,width,'hm:177',triple,'同一次 chunk。',i-1,i>0));
    } else parts=['Q','K','V'].map((tag,i)=>p('compute',tag+' 线性投影',width,'hm:'+(179+i),x,'',{lane:i-1}));
    parts=parts.map((a,i)=>p('view','QKV'[i]+' 拆头',dims,'hm:'+(185+i),a,'',{lane:i-1}));
  }
  for (let i=0;i<2;i++) {
    const ref=video?'hv:'+(314+i):'hm:'+(189+i), tag=i?'K':'Q', lane=i-1;
    let h=parts[i];
    if (video) h=p('cast',tag+' 升至单精度','FP32',ref,h,'',{lane});
    h=p('compute',tag+' 逐头 RMSNorm',dims,ref,h,'',{lane});
    parts[i]=video?p('cast','还原 '+tag+' 精度',dims,ref,h,'',{lane}):h;
  }
  if (video) {
    const phases=p('cast','对齐两张旋转表','cos · sin','hv:317-321',map,'解码器从视频网格单独计算相位。');
    const slices=parts.slice(0,2).map((z,i)=>p('split','切分 '+'QK'[i]+' 前后缀',p.like('每头 48 + 16',z),'hv:'+(322+i),z,'旋转前 48 维，保留后 16 维。',{lane:i-1}));
    const halves=slices.map((z,i)=>p('split','对半分前缀',p.tensor('每头 24 + 24',32*48,'heads'),'hv:'+(324+i),z,'',{lane:i-1}));
    const turn=halves.map((z,i)=>p('join','取负并交换顺序',p.like('[−x₂, x₁]',z),'hv:'+(326+i),z,'',{lane:i-1}));
    for(let i=0;i<2;i++) parts[i]=p('join','旋转 '+'QK'[i]+' 并接回尾部',dims,'hv:'+(328+i),[slices[i],turn[i],phases],'',{lane:i-1});
  }
  p('call','非因果自注意力',dims,video?'hv:331-338':'hm:199-208',parts,
    video?'含四个寄存位置与一个零位置。':'上下文精炼层没有传入旋转表。');
  p('view','合并各头',width,video?'hv:339':'hm:209');
  if (!video) p('cast','对齐查询精度','dtype(Q)','hm:209');
  return p('compute','输出投影',video?width:p.rows('C',5376),video?'hv:340':'hm:210');
}

export function blockInstructions({n,put:p,inputs,shape,variant}) {
  const video=n.unit.stack==='decoder', [x]=inputs;
  function norm(z,line) {
    if (video) z=p('cast','输入升至单精度','FP32',line,z);
    const h=p('compute','逐行 RMSNorm',shape,line,z);
    return video?p('cast','匹配注意力权重',shape,line,h):h;
  }
  const z=norm(x,video?'hv:393':'hm:279');
  let out=project(p,z,video,variant,inputs[1]);
  if (video) out=p('compute','乘第一组增益',shape,'hv:394',out,'',{param:'scale1'});
  else out=p('call','经过 Dropout',shape,'hm:211',out);
  const h=p('join','第一次残差相加',shape,video?'hv:394':'hm:279',[x,out]);
  const f=norm(h,video?'hv:395':'hm:280');
  const inner=video?p.rows('B+5',8192):p.rows('C',14336);
  const linear=p('compute','值与门联合投影',video?p.rows('B+5',16384):p.rows('C',28672),'swiglu:144',f);
  const up=p.fork('取出值分支',inner,'swiglu:145',linear,'沿末轴拆成两份。',-1);
  p.fork('取出门分支',inner,'swiglu:145',linear,'同一次调用交付。',1,true);
  const gate=p('compute','门支路 SiLU',inner,'swiglu:146',null,'',{lane:1});
  p('join','按位相乘',inner,'swiglu:146',[up,gate]);
  p('call','经过 Dropout',inner,'ffimpl:1735-1747');
  let y=p('compute','投回残差宽度',shape,'ffimpl:1737-1747');
  if (video) y=p('compute','乘第二组增益',shape,'hv:396',y,'',{param:'scale2'});
  return p('join','第二次残差相加',shape,video?'hv:396':'hm:280',[h,y]);
}
