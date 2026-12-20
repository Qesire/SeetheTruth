// FL2VA uses still keyframes as images. P counts all image patches,
// C the full prompt including the P/4 image placeholders. Image grid
// and multimodal positions survive very different parts of this call.
export function visualPatch({put:p,inputs:[grid],shape}) {
  const pixels=p('cast','对齐视觉塔类型',p.tensor('P × 1536',1536),'qwen:1060',grid,
    '每个图块有 3 × 2 × 16 × 16 个数值。实际类型相同时可沿用输入。');
  p('view','拆出局部图块',p.channels('P × 3 × 2 × 16 × 16',3),'qwen:71-74',pixels);
  p('cast','对齐卷积权重','视觉计算精度','qwen:75');
  p('compute','三维卷积嵌入',p.channels('P × 1152 × 1³',1152),'qwen:75');
  const rows=p('view','展平卷积输出',shape,'qwen:75');
  const axes=p('index','取图块网格','逐图 t、h、w','qwen:642-648',grid,'下方的网格操作按关键帧重复。');
  const h=p('compute','纵向插值坐标','h 个值','qwen:649',axes,'在预训练位置表的 48 行间均匀取值。',{lane:-1});
  const w=p('compute','横向插值坐标','w 个值','qwen:650',axes,'位置表共 2304 行，对应 48 × 48 个格点。',{lane:1});
  const corners=p('index','求上下左右格点','下取整 · 边界截断','qwen:652-655',[h,w]);
  const delta=p('compute','计算格内偏移','δh、δw','qwen:657-658',[h,w,corners]);
  const idx=p('index','四角行号','4 × hw','qwen:660-668',corners,'每个坐标查四个相邻位置。',{lane:-1});
  const weights=p('compute','双线性权重','4 × hw','qwen:670-675',delta,'四个乘积之和为 1。',{lane:1});
  const listI=p('move','收集格点序号','主机列表','qwen:677-678',idx,'逐角交替收集索引和权重，共四次。',{lane:-1});
  const listW=p('move','收集插值权重','主机列表','qwen:679',weights,'每一角对应前一项的同一组位置。',{lane:1});
  const ii=p('move','发送格点序号','long · 位置表设备','qwen:681',listI,'',{lane:-1});
  const ww=p('cast','发送并转换权重','位置表设备与精度','qwen:682-684',listW,'',{lane:1});
  const corner=p('read','查四角位置嵌入',p.rows('4 × P',1152),'qwen:685',ii,'本路径每张关键帧在视觉网格上占一个时间格。',{param:'visual.pos_embed.weight'});
  p('compute','按角加权',p.rows('4 × P',1152),'qwen:685',[corner,ww]);
  const sum=p('compute','四角求和',shape,'qwen:686');
  p('split','按图像分段',p.rows('hw',1152),'qwen:688',[sum,axes]);
  p('move','沿时间重复',p.rows('thw',1152),'qwen:692-693',null,'每张图按自己的时间长度展开。');
  p('view','拆出块内坐标',p.like('t × h/2 × 2 × w/2 × 2'),'qwen:695');
  p('view','将块内坐标移至末端',p.like('t × h/2 × w/2 × 2 × 2'),'qwen:696');
  p('view','展平成合并顺序',p.rows('thw',1152),'qwen:697-699');
  const pos=p('join','拼接各图位置',shape,'qwen:700');
  return p('join','叠加位置编码',shape,'qwen:717',[rows,pos]);
}

export function visualMap({put:p,inputs:[grid,patch],shape}) {
  const max=p('move','读出最大空间边长','主机标量','qwen:604-606',grid);
  p('index','枚举空间位置','0 … 边长 − 1','qwen:88',max);
  const table=p('compute','位置与频率外积',p.rows('边长',18),'qwen:89',null,
    '每头 72 维。分配给两个空间轴，再取一半构造角频率。',{param:'visual.rotary_pos_emb.inv_freq'});
  const length=p('move','读回图块总数','P = Σ thw','qwen:610',grid);
  const buf=p('write','分配坐标表','P × 2','qwen:611',length);
  const ids=p('index','枚举块与块内位置','h/2、w/2、2、2','qwen:614-620',grid,'每张图像分别生成块坐标。');
  const y=p('compute','还原图块纵坐标','2 × 块行 + 块内行','qwen:623',ids,'',{lane:-1});
  const x=p('compute','还原图块横坐标','2 × 块列 + 块内列','qwen:624',ids,'',{lane:1});
  const yy=p('view','广播纵坐标','hw','qwen:626',y,'',{lane:-1});
  const xx=p('view','广播横坐标','hw','qwen:627',x,'',{lane:1});
  const pair=p('join','堆叠平面坐标','hw × 2','qwen:629',[yy,xx],
    '静态关键帧的时间格为 1，跳过第 631 至 632 行的多帧重复。');
  const coords=p('write','按偏移填坐标','P × 2','qwen:634-636',[buf,pair]);
  p('index','查纵横频率',p.tensor('P × 2 × 18',36,'phase'),'qwen:638',[table,coords]);
  const freq=p('view','合并空间轴',p.tensor('P × 36',36,'phase'),'qwen:639');
  const count=p('read','核对视觉行数','P','qwen:721',patch);
  p('view','按视觉行展平',p.rows('P',1152),'qwen:722',[patch,count],
    '形状在这里保持，主视觉栈仍接收此前的图块表示。',{note:'视觉主支的输入视图'});
  p('view','按行展开频率',p.rows('P',36),'qwen:723',[freq,count]);
  const angles=p('join','频率自拼接',p.rows('P',72),'qwen:724');
  const cos=p('compute','余弦表',p.tensor('P × 72',72,'phase'),'qwen:725',angles,'',{lane:-1});
  const sin=p('compute','正弦表',p.tensor('P × 72',72,'phase'),'qwen:725',angles,'',{lane:1});
  const sizes=p('compute','计算各图的行数','h × w','qwen:727',grid);
  p('move','按时间格展开长度','每段一个长度','qwen:727', [sizes,grid]);
  p('compute','累计分段边界','int32','qwen:727-734');
  const offsets=p('join','补零作为首界','段数 + 1','qwen:735');
  return p('state','交付视觉定位表',shape,'qwen:737-744',[cos,sin,offsets],
    '27 层共用两份旋转表和累计行界。');
}

export function imageTokens({put:p,inputs:[rows,image,grid],shape}) {
  p('compute','按图求块数','t × h × w','qwen:1062',grid);
  p('compute','折算合并后的行数','每图 thw / 4','qwen:1062');
  const lengths=p('move','读回每张图行数','主机列表','qwen:1062',null,'tolist 请求主机侧长度，每张图的行数可以不同。');
  p('split','按图拆视觉行',p.rows('各图 thw/4',5120),'qwen:1063',[image,lengths],
    '按行轴拆分，各段保留 5120 维。各段共有 P/4 行。');
  const joined=p('join','按图序拼接',p.rows('P/4',5120),'qwen:1139');
  const aligned=p('cast','匹配嵌入设备与精度',p.rows('P/4',5120),'qwen:1139',[joined,rows]);
  const where=p('index','匹配图像占位符','C 个布尔值','qwen:1087',grid,'按词号匹配，所有关键帧都沿图像路径输入。');
  const video=p('index','匹配视频占位符','C 个布尔值','qwen:1088',grid,'本路径没有输入视频片段。');
  p('compute','统计图像占位数','应为 P/4','qwen:1090',where,
    '计数用于报告错误，下一步的检查比较元素总数。',{note:'异常时报告占位数'});
  const mask=p('view','扩展图像掩码','C × 5120 · 布尔','qwen:1091',[where,rows]);
  const local=p('move','对齐图像掩码设备','布尔 · 嵌入设备','qwen:1091',[mask,rows]);
  const selected=p('index','选出图像位置元素','掩码为真的元素','qwen:1092',[rows,local]);
  const valid=p('guard','核对元素总数','相等才继续','qwen:1092-1095',[selected,aligned],
    '两边元素数必须相同。占位或特征数量不匹配时，在写入前报错。');
  p('compute','统计视频占位数','0','qwen:1097',video,'只用于诊断。',{note:'视频路径无输入'});
  p('view','扩展视频掩码','C × 5120 · 布尔','qwen:1098',[video,rows]);
  p('move','对齐视频掩码设备','布尔 · 嵌入设备','qwen:1098',null,
    '当前调用只接收第一个返回值，第二份掩码随后丢弃。',{note:'未使用的视频掩码'});
  const x=p('write','按掩码填入特征',shape,'qwen:1143',[rows,local,aligned,valid],
    '核验通过后，masked_scatter 生成替换了图像行的新嵌入表。');
  const taps=p('index','取逐行视觉位置','C 个布尔值','qwen:1169-1170',local,
    '只取第一列。三处分支各自对同一集合选行。');
  for (const tap of ['tap0','tap1','tap2']) p.branch(tap,taps);
  return p('state','交给图文栈',shape,'qwen:1171-1177',x,
    '保留回填过的行表。深层特征列表单独交给语言栈，在前 3 层后逐次写入。');
}

export function languageMap({put:p,inputs:[text,input],shape}) {
  const ones=p('write','分配位置表','3 × 1 × C','qwen:939-945',input,'图文完整前向不读上一轮的位置缓存。');
  const valid=p('move','对齐词号与有效位','有效位 · 词号设备','qwen:947',input);
  const ids=p('index','筛选有效词号','C 个词号','qwen:949',[input,valid]);
  const starts=p('index','查视觉起点','每图一个起点','qwen:951',ids);
  const types=p('index','读起点后的类型','图像或视频','qwen:952',[ids,starts]);
  const counts=p('compute','按类型计数','图像数 · 视频数','qwen:953-954',types);
  const tokens=p('move','读回词号列表','主机列表','qwen:955',ids);
  const span=p('index','寻找下一图像区间','起止行号','qwen:956-976',[tokens,counts],
    '对每个图像区间执行一次。先处理图像前的文字，再写入图像坐标。');
  const grid=p('index','取对应图块网格','t、h、w','qwen:969-976',[input,span]);
  const lattice=p('move','读出合并后的三轴','t、h/2、w/2','qwen:987-991',grid,
    '分别调用 item 取出标量。两条空间轴按合并倍率缩小。');
  const start=p('index','取区间起始位置','上一段最大位置 + 1','qwen:992-994',span,
    '第一段从 0 开始。后面的区间接续上一段的最大坐标。');
  const words=p('view','三轴共享文字位置','3 × 文字长度','qwen:995',start);
  const t=p('index','枚举时间坐标','thw / 4','qwen:998',lattice,'',{lane:-1});
  const h=p('index','枚举行坐标','thw / 4','qwen:999',lattice);
  const w=p('index','枚举列坐标','thw / 4','qwen:1000',lattice,'',{lane:1});
  const image=p('join','堆叠并平移图像坐标','3 × (thw / 4)','qwen:1001',[t,h,w,start]);
  const end=p('state','推进区间起点','跳过本图占位','qwen:1002',[span,lattice]);
  const rest=p('view','追加末尾文字位置','三轴共享','qwen:1004-1007',[image,end,tokens],
    '全部图片处理后补齐末段。',{conditional:true});
  const table=p('join','拼合各段位置','3 × C','qwen:1009',[words,image,rest]);
  const device=p('move','发送三轴位置表','3 × C','qwen:1010',[table,ones]);
  const pos=p('write','写入有效位置','3 × 1 × C','qwen:1010',[device,valid,ones]);
  p('compute','计算位置偏移','最大位置 + 1 − C','qwen:1011',[table,tokens]);
  p('move','发送位置偏移','1 × 1','qwen:1012');
  p('state','保存位置偏移','rope_deltas','qwen:1207',null,
    '模型保留续写偏移。本次完整图文前向没有后续增量解码。',{note:'图文模型的外部状态'});
  const cache=p('index','枚举缓存位置','0 … C−1','qwen:816-820',text,'即使关闭缓存，因果掩码仍需要连续位置。');
  const primary=p('index','取首轴位置','C 个位置','qwen:828-832',pos);
  const mask=p('call','构造因果掩码','按文本位置','qwen:834-841',[primary,text,input,cache],
    '按注意力实现选择掩码表示，不能据此推断已分配完整方阵。');
  const freq=p('view','扩展逆频率',p.tensor('3 × 1 × 64 × 1',64,'phase'),'qwen:323',pos,
    '同一组逆频率复制到三轴视图。',{param:'rotary_emb.inv_freq'});
  const axes=p('cast','位置加轴转单精度','3 × 1 × 1 × C','qwen:324',pos);
  p('compute','位置与频率相乘',p.tensor('3 × 1 × 64 × C',64,'phase'),'qwen:326-328',[freq,axes,text],
    '显式关闭自动混合精度。输入行表提供设备信息。');
  const angles=p('view','将频率轴置后',p.tensor('3 × 1 × C × 64',64,'phase'),'qwen:328');
  const base=p('view','取时间轴作底表',p.tensor('1 × C × 64',64,'phase'),'qwen:309',angles);
  const height=p('write','交错写入高度角',p.like('第 1、4 … 58 位',base),'qwen:310-313',[angles,base],
    '从零编号。以 3 为步长，覆盖 20 个角。');
  p('write','交错写入宽度角',p.like('第 2、5 … 59 位',height),'qwen:310-313',[angles,height],
    '保留时间轴 24 个角，高度和宽度各 20 个角。');
  const ph=p('join','自拼接到头宽',p.tensor('1 × C × 128',128,'phase'),'qwen:330');
  const cos=p('compute','余弦与缩放',p.like('cos · FP32',ph),'qwen:331',ph,'',{lane:-1});
  const sin=p('compute','正弦与缩放',p.like('sin · FP32',ph),'qwen:332',ph,'',{lane:1});
  const co=p('cast','余弦转回输入类型',p.like('cos · 头宽 128',cos),'qwen:334',[cos,text],'',{lane:-1});
  const si=p('cast','正弦转回输入类型',p.like('sin · 头宽 128',sin),'qwen:334',[sin,text],'',{lane:1});
  return p('state','交给语言栈',shape,'qwen:849-857',[primary,cache,mask,co,si],
    '64 层共用旋转表、掩码和位置。行的数值在各层分别更新。');
}
