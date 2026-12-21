import { decodeInstructions } from './atlas-instruction-decode.js';
import { visualPatch, visualMap, imageTokens, languageMap } from './atlas-instruction-embedding.js';

function pack(p,x,shape) {
  p('guard','检查整除条件',p.channels('1 × 2 × 2',24),'hinit:57-60',x);
  p('view','拆出块内三轴',p.like('按时空维拆分'),'hinit:62-71');
  p('view','移动块内轴',p.like('通道与局部位置置后'),'hinit:72');
  p('view','展平为行',shape,'hinit:73');
  return p('move','请求连续布局',shape,'hinit:73');
}

function sample({tree,wan,inputs,put:p,n,shape}) {
  const [v,x,grid]=inputs;
  if (wan) {
    const velocity=p('cast','速度升精度','FP32','ws:80-81',v);
    const s=p('read','本步噪声级转为标量','σₖ · item()','ws:82',grid);
    const old=p('cast','旧目标升精度','FP32','ws:83',x);
    const correction=p('compute','按当前噪声级缩放',p.like('σₖ v',velocity),'ws:83',[velocity,s]);
    const z=p('compute','还原去噪估计',p.like('x − σₖ v',old),'ws:83',[old,correction]);
    let next=z;
    if (tree.step+1<tree.spec.calls) {
      const t=p('read','读取下一噪声级','σₖ₊₁ · item()','ws:85-86',grid);
      const add=p('compute','按下一噪声级缩放',p.like('σₖ₊₁ v',velocity),'ws:87',[velocity,t]);
      next=p('join','加回下一份噪声',p.like('估计 + σₖ₊₁ v',z),'ws:87',[z,add]);
    }
    const y=p('cast','恢复旧目标精度',shape,'ws:89',[next,x]);
    return p('write','替换潜视频',shape,'ws:89',y,'这里按 D4 讲义选步，更新对照 LightX2V 的蒸馏调度器。末步跳过加回分支。');
  }
  const audio=n.id==='nextA', src=audio?'hloop:235-240':'hloop:229-234';
  const velocity=p('cast','取目标速度','有效行 · FP32',src,v);
  const t=p('read','读取本路时刻',audio?'tₐ[k]':'tᵥ[k]',src,grid);
  const old=p('view','取可写目标段',shape,src,x,'保留前面的条件行。轨迹按 FL2VA 的确定性调度分支展开。');
  let current;
  if (tree.step===0) {
    const lookup=p('move','时间匹配调度设备','本路时刻','hs:217-218',t);
    const match=p('index','查找相等时刻','nonzero','hs:219-223',[grid,lookup]);
    current=p('state','初始化本路步号','索引 → 主机整数','hs:224',match,'仅第一次调用定位步号。');
  } else current=p('read','沿用本路步号','k = '+tree.step,'hs:297-298',[],'来自上次调用结尾的递增。');
  const typed=p('cast','时间对齐目标','dtype(x) · device(x)','hs:319',[t,old]);
  p('compute','计算 1 − t','σ(t)','hs:319',typed);
  const sigma=p('view','补足广播轴','σ(t)','hs:320-321');
  const correction=p('compute','缩放本路速度',p.like('σ(t) v',velocity),'hs:322',[sigma,velocity]);
  const z=p('compute','计算去噪估计',p.like('x + σ(t) v',old),'hs:322',[old,correction]);
  const s=p('cast','加载当前噪声级','σₖ','hs:325-326',[grid,old,current]);
  const s1=p('cast','加载下一噪声级','σₖ₊₁','hs:327',[grid,old,current]);
  const r=p('compute','噪声级之比','r = σₖ₊₁ / σₖ','hs:328',[s1,s]);
  const left=p('cast','旧目标对齐计算精度','dtype(compute)','hs:329',old,'',{lane:-1});
  const weighted=p('compute','加权旧目标',p.like('r x',old),'hs:329',[left,r],'',{lane:-1});
  const right=p('compute','取互补权重','1 − r','hs:329',r,'',{lane:1});
  const clean=p('cast','估计对齐计算精度','dtype(compute)','hs:329',z,'',{lane:1});
  const update=p('compute','加权估计',p.like('(1 − r) 估计',z),'hs:329',[right,clean],'',{lane:1});
  const next=p('join','混合新旧目标',p.like('r x + (1 − r) 估计',old),'hs:329',[weighted,update],
    '当 σ(t) = σₖ 时，实数运算化简为 x + (tₖ₊₁ − tₖ) v。浮点舍入路径仍取决于实现。');
  const result=p('cast','恢复目标精度',shape,'hs:330',next);
  p('state','递增本路步号','k → k + 1','hs:332',current,'两个调度器各维护自己的步号。',{note:tree.step+1===tree.spec.calls?'本轮结束，调度器到达终点':'下次调用读取'});
  return p('write',audio?'覆写目标音频':'覆写目标视频',shape,src,result);
}

export function boundaryInstructions(ctx) {
  const {tree,wan,n,inputs,put:p,shape}=ctx;
  const [a,b,c,j]=inputs;
  switch(n.id) {
    case 'prompt': return p('read','接收提示词','字符串',wan?'wpipe:298-309':'hen:267-270',[]);
    case 'image':
      if (wan) {
        p('read','像素转张量',p.channels('RGB',3),'wpipe:259',[]);
        p('compute','平移并缩放',p.like('(x − 0.5) / 0.5'),'wpipe:259');
        return p('move','送入执行设备',shape,'wpipe:259');
      }
      p('read','读取给定关键帧',p.channels('首帧或末帧',3),'hresize:120-124',[]);
      p('index','确定目标宽高','画布大小','hresize:126-135');
      return p('compute','按约定缩放裁剪',shape,'hresize:137-161',['i0','i1'],'尺寸匹配时可复用，选用的预处理策略决定裁剪路径。');
    case 'canvas':
      if (!wan) return p('read','记录画布和锚点','帧数 · 画布 · 锚点','hresize:120-135',a,'帧数来自请求，首尾画面的位置不需要读取潜视频。');
      p('index','读取宽高比','高 / 宽','wpipe:261-263',a);
      p('compute','按步幅和块宽对齐','潜网格 H × W','wpipe:264-271');
      return p('compute','对齐序列容量','按并行度补齐','wpipe:273-275');
    case 'mask': {
      p('write','分配全一掩码',p.channels('1 × F × H × W',1),'wpipe:289',a);
      const mask=p('write','将后续帧置零',p.like('只保留首帧'),'wpipe:290');
      const head=p('index','取已知位',p.like('时间轴首位'),'wpipe:292',mask);
      const copies=p('move','重复首帧掩码',p.like('首位重复 4 次'),'wpipe:292',head);
      const tail=p('index','取其余位置',p.like('后续 F−1 帧',mask),'wpipe:292',mask);
      p('join','沿时间连回掩码',p.channels('1 × (F+3) × H × W',1),'wpipe:291-294',[copies,tail]);
      p('view','拆出 4 帧一组',p.channels('1 × T × 4 × H × W',4),'wpipe:295');
      p('view','时间组换至通道轴',p.channels('1 × 4 × T × H × W',4),'wpipe:296');
      return p('index','取出首个样本',shape,'wpipe:296');
    }
    case 'pad': {
      p('view','插入批次轴',p.like('1 × 3 × 高 × 宽',a),'wpipe:317',a);
      const host=p('move','将首帧送回主机',p.like('CPU'),'wpipe:317');
      const resized=p('compute','双三次插值',p.like('对齐目标画布',host),'wpipe:316-318',[host,b]);
      const front=p('view','换轴并保留首帧',p.channels('3 × 1 × H₀ × W₀',3),'wpipe:316-318',resized);
      const zero=p('write','填入后续零帧',p.channels('3 × (F−1) × H₀ × W₀',3),'wpipe:319',b);
      p('join','沿时间拼接',shape,'wpipe:315-321',[front,zero]);
      return p('move','送到编码设备',shape,'wpipe:321');
    }
    case 'conditioning': return p('join','掩码在前','4 + 16 → 20','wpipe:323',inputs);
    case 'tokenize': {
      p('move','安放文字编码器','执行设备或 CPU','wpipe:302-310',a,'本路径只取 D4 讲义所需的正向条件。');
      const pair=p('call','分词并加入特殊标记','ID · 掩码','wt5:507-508');
      const ids=p('move','发送词号','S 个整数','wt5:509',pair);
      p.branch('t50',ids);
      return p('move','发送掩码','S 个位置','wt5:510',pair,'掩码在每层复用，也供编码前统计有效长度。');
    }
    case 't5Lengths':
      p('compute','找出有效位置','mask > 0','wt5:511',a);
      p('compute','沿位置轴求和','每个样本 1 个长度','wt5:511');
      return p('cast','保存有效长度','L · long','wt5:511');
    case 'framePixels':
      p('move','转为数组再取张量',p.channels('H × W × 3',3),'hen:372',a,'按给定关键帧列表顺序分别调用。');
      p('move','发送像素',p.channels('主机 → 执行设备',3),'hen:372');
      return p('view','通道置前并补单轴','1 × 3 × 1 × H × W','hen:372');
    case 'vaeStats':
      p.branch('vae19',p('read','准备潜空间统计量','CPU · 24 通道','hen:127-128',[],'编码后才用于标准化。'));
      return p('read','准备像素统计量','RGB · μ 与 std','hen:129-130',a,'仅取像素设备信息。');
    case 'prepareText': {
      const pixels=p('compute','图像预处理','像素 · 图块网格','hen:277-280',b);
      const size=p('index','计算图像位置数','P / 4','hen:287-289',pixels);
      const pics=p('join','放置图像占位符','边界 · 图像 · 标签','hen:290-297',size);
      const words=p('compute','切分提示词','token ID','hen:298',a);
      return p('join','拼合图文与标签','C 个位置','hen:299-300',[pics,words,pixels]);
    }
    case 'qwenInputs': {
      const ids=p('move','准备词号','long · 执行设备','hen:72',a);
      const tags=p('compute','标识词号的模态','long · 执行设备','hen:73',a);
      const vision=p('cast','发送并转换图块',p.rows('P',1536),'hen:75-77',a,'每个图块有 3 × 2 × 16 × 16 个值，按视觉编码器精度发送。');
      const grid=p('move','发送图块网格','图数 × 3','hen:75-77',a,'图块计数保留索引类型。输入字典先插入像素，再插入网格。');
      p('call','按需执行加载钩子','pre_forward','hen:88-90',[],'挂载了模型卸载钩子时先准备权重。',{conditional:true,note:'进入图文模型'});
      const all=p('write','创建有效位表','ones_like(ID)','hen:93',ids);
      return p('call','调用图文模型',shape,'hen:91-98',[ids,tags,all,vision,grid],'请求中间态，关闭 KV 缓存。');
    }
    case 'wordRows':
      return p('read','查图文嵌入',shape,'qwen:1132',a,'图文模型取中间态，调用时关闭 KV 缓存。',{param:'embed_tokens.weight'});
    case 'visionPatch': return visualPatch(ctx);
    case 'visionMap': return visualMap(ctx);
    case 'merge':
      p('compute','先归一化',p.rows('P',1152),'qwen:103-104',a,
        '最后一次合并使用 1152 维归一化。三处 DeepStack 则在合并后按 4608 维归一化。');
      p('view','合并相邻 2 × 2',p.rows('P/4',4608),'qwen:104');
      p('compute','逐行投影',p.rows('P/4',4608),'qwen:105');
      p('compute','GELU 激活',p.rows('P/4',4608),'qwen:105');
      return p('compute','投影至图文宽度',shape,'qwen:105');
    case 'tokens': return imageTokens(ctx);
    case 'languageMap': return languageMap(ctx);
    case 'tap0': case 'tap1': case 'tap2': {
      const mask=p('move','对齐视觉位置掩码','目标设备','qwen:879',[c,a]);
      const extra=p('cast','匹配视觉行设备',p.like('目标设备与类型',b),'qwen:880',[b,a]);
      p('index','筛选图像行',p.rows('P/4',5120),'qwen:881',[a,mask]);
      const selected=p('move','复制选定的行',p.rows('P/4',5120),'qwen:881');
      const updated=p('compute','加入深层特征',p.rows('图像行',5120),'qwen:881',[selected,extra]);
      return p('write','仅回填视觉行',shape,'qwen:882',[a,updated,mask]);
    }
    case 'finalText':return p('compute','执行末端 RMSNorm',shape,'qwen:867-872',a,'这一份末层结果不进入生成模型。');
    case 'condition':
      p('index','取已保存的第 50 份层输出',shape,'hen:91-99',a,'hidden_states[50] 来自图文第 50 层（源码索引 49）。此时第 51–64 层已经执行完毕。');
      return p('cast','按端口转换设备与类型',shape,'hen:99');
    case 'textTags':return p('write','保存整型图文标签','long · C','hen:313',a);
    case 'layout':
      p('guard','核对画布整除条件','高 · 宽','hinit:382-397',a);
      p('compute','对齐视频帧数','17n + 5','hinit:399-418');
      return p('compute','求潜网格和音频长度',shape,'hinit:420-426');
    case 'position': {
      if (wan) {
        p('read','读出原始分块网格','T、H/2、W/2','wm:450',a,'从展平前的卷积输出取尺寸。');
        return p('join','逐样本堆叠网格',shape,'wm:449-450');
      }
      const addr=p('write','分配三轴坐标表','N × 3 · FP64','hinit:318-322',[a,b]);
      const words=p('write','填入图文位置','首轴 0 至 C−1','hinit:323',[addr,a]);
      const plane=p('compute','生成空间平面网格','高度 · 宽度','hinit:325',b);
      const anchors=p('write','填入参考锚点','首帧或末帧位置','hinit:327-343',[words,plane,b]);
      const audio=p('write','填入左右声道','时间相同 · 横坐标分开','hinit:347-354',[anchors,b]);
      const video=p('write','填入视频时空网格','按帧和空间展平','hinit:356-359',[audio,b,plane]);
      const indices=p('index','构造三套行索引','视觉 · 音频 · 图文','hinit:362-366',b);
      const tags=p('write','按行填模态标签','N · long','hinit:368-371',[indices,a]);
      const positions=p('cast','按设备调整坐标精度','N × 3','hinit:450-451',video);
      const tokens=p('move','发送模态标签','N · long','hinit:452',tags);
      const v=p('move','发送视觉行号','R + V','hinit:453',indices);
      const aIdx=p('move','发送音频行号','A','hinit:454',indices);
      const text=p('move','发送图文行号','C','hinit:455',indices);
      return p('state','交付坐标和行号','坐标 · 标签 · 行号','hinit:457',[positions,tokens,v,aIdx,text]);
    }
    case 'refNoise': {
      const z=p('compute','按参考形状抽取噪声',p.channels('FP32',24),'hinit:965-966',a);
      const x=p('move','送回执行设备',p.channels('CPU → 执行设备',24),'hinit:970-972',a);
      p('read','取关键帧噪声时刻','keyframe_noise_aug','hinit:971',[]);
      p('cast','对齐参考设备与精度','dtype(z) · device(z)','hs:253',['i2',x]);
      const t=p('view','补足广播轴','t','hs:254-255');
      return p('join','一次性混入噪声','t z + (1−t) ε','hs:256',[x,z,t]);
    }
    case 'reference': case 'vrows':
      if (n.id==='vrows') p('cast','对齐设备和类型','FP32','hinit:879',a);
      pack(p,null,shape);
      if (n.id==='reference') {
        p('join','合并给定画面',p.rows('R',96),'hinit:973-974');
        p('guard','核对预留行数','R 行','hinit:978-983');
      }
      return;
    case 'vnoise': case 'anoise':
      return p('compute',n.id==='vnoise'?'抽取视频噪声':'直接抽取声道行',shape,n.id==='vnoise'?'hinit:865-878':'hinit:881-887',a,'当前路径未传入目标潜变量，采用请求的生成器。');
    case 'arows': return p('write','保存声道优先行',shape,'hinit:881-895',a,'只有传入既有潜变量时才走 permute 和 reshape。');
    case 'noise': {
      if (wan) {
        p('state','初始化生成器','seed','wpipe:277-279',[]);
        return p('compute','抽取初始潜视频',shape,'wpipe:280-288',[a,'i0']);
      }
      const video=p('join','接入参考前缀',p.rows('R+V',96),'hinit:1033',[c,a]);
      return p('state','分别保留两路状态','视频 · 音频','hinit:1033-1036',[video,b]);
    }
    case 'grid': {
      if (wan) {
        p('compute','生成基础网格','1000 个非终点','ws:25-27',[]);
        p('compute','移动噪声级','shift · 5','ws:28-29');
        p('index','按 D4 选择四步','4 次预测','ws:31',null,'四步序列与参数取自讲义，调度代码接受外部配置。');
        return p('move','分开存放时间步与 σ','执行设备 · CPU','ws:32-33');
      }
      const grids=['视频','音频'].map((tag,i)=>{
        const opts={lane:i?1:-1};
        p('call','设置'+tag+'调度器','50 点 · 49 次预测','hinit:'+(1252+i),[],'本例按图上网格设置。',opts);
        p('compute','生成均匀端点','1 → 0 · FP32','hs:176',null,'',opts);
        p('compute','移动'+tag+'网格','shift = '+(i?3:12),'hs:177',null,'',opts);
        p('index','去除连续重复项','σ 序列','hs:179',null,'',opts);
        const grid=p('guard','核对单调性和终点','严格递减 · 终点 0','hs:195-196',null,'',opts);
        const sigmas=p('move','保存'+tag+'噪声级','含末端点','hs:198',grid,'',opts);
        const timesteps=p('move','计算并发送时刻','1 − σ · 排除末点','hs:200',grid,'',opts);
        return p('state','重置'+tag+'步号','等待首次匹配','hs:201-203',[sigmas,timesteps],'',opts);
      });
      const times=p('read','成对读取两个时刻','逐步取 tᵥ 和 tₐ','hinit:1257-1273',grids,'下方重复 49 次，视频与音频在同一步使用不同的时刻。');
      const fixed=p('compute','条件时刻取较大值','max(tᵥ, tᵣ)','hinit:1268',times);
      const v=p('move','取视觉行号','索引 → CPU','hinit:1235',a);
      const aud=p('move','取声道行号','索引 → CPU','hinit:1236',a);
      const all=p('write','全表先填视频时刻','N 个位置 · FP32','hinit:1238-1239',[v,aud,times]);
      const refs=p('write','覆盖关键帧时刻','R 行','hinit:1240',[all,v,fixed]);
      const map=p('write','覆盖目标音频时刻','A 行','hinit:1241-1242',[refs,aud,times],'FL2VA 音频前缀为空。图文行仍使用视频时刻。');
      const unique=p('index','排序去重并反查行号','unique · inverse','hinit:1243',map);
      const values=p('move','发送不同时刻','I 个时刻','hinit:1258-1260',unique);
      const ids=p('move','发送反查表','N 个行号','hinit:1258-1260',unique);
      return p('state','保存整轮时间计划','每步一对表','hinit:1257-1273',[values,ids]);
    }
    case 'clock': {
      if (!wan) {
        const times=p('read','取本轮行时间计划','I 个时刻 · N 个索引','hloop:114-115',a);
        const args=p('index','筛选前向参数','按调用签名','hloop:118-121',p.input('position','poswave'));
        const [ref,video]=tree.records.get('video').reads;
        const audio=tree.records.get('audio').reads[0];
        p.video=p('view','视觉行增加批次轴','1 × (R+V) × 96','hloop:124',[p.input(ref,'video'),p.input(video,'video')],
          '固定前缀和当前目标段已在同一张表中。',{lane:-1,width:96});
        p.audio=p('view','声道行增加批次轴','1 × A × 32','hloop:125',p.input(audio,'audio'),'',{lane:1,width:32});
        p.words=p('read','读取图文嵌入','1 × C × 5120','hloop:126',p.input('condition','embed'),'已含批次轴。',{width:5120});
        return p('call','提交本次前向','时刻 · 布局 · 条件','hloop:123-132',[times,args],
          '此处进入前向函数，下面先检查位置、标签与时间索引，再投影各路。');
      }
      const state=tree.records.get('concat').reads[0];
      p.latents=p('move','潜变量对齐设备','16 × T × H × W','wpipe:383',p.input(state,'concat'),'沿用本轮旧目标。',{width:16,layout:'grid'});
      p('move','堆叠本轮时间张量','执行设备','wpipe:384-386',a);
      p('index','按阈值选专家',tree.expert,'wpipe:189-194');
      p('move','卸载非活动专家','执行设备 → CPU','wpipe:195-199',null,'启用卸载或在 CPU 初始化时才检查设备。',{conditional:true});
      return p('move','按需驻留活动专家','CPU → 执行设备','wpipe:200-204',null,'D4 轨迹关闭 CFG，参考工程的双预测不计入本轨迹。',{conditional:true});
    }
    case 'freqs': {
      p('guard','核对首帧条件','I2V 必须有 y','wm:437-438',p.input('conditioning','concat'),'缺失时停止前向。',{note:'进入专家前向'});
      const ready=p('read','读取卷积权重设备','当前专家的设备','wm:440',a,'',{param:'patch_embedding.weight.device'});
      const test=p('guard','比较频率表设备','仅不同时转移','wm:441',ready,'',{param:'freqs.device'});
      return p('move','旋转表匹配专家设备',shape,'wm:442',test,
        '设备已匹配时沿用原频率表。当前专家所有层读取同一份表。',{conditional:true});
    }
    case 'concat':
      return p('join','沿通道装配',shape,'wm:444-445',[p.latents,b]);
    case 'patchConv': {
      const z=p('view','增加批次维',p.channels('1 × 36 × T × H × W',36),'wm:448',a);
      return p('compute','三维分块卷积',shape,'wm:448',[z,b],'空间步幅为 2，时间步幅为 1。',{param:'patch_embedding'});
    }
    case 'patchRows':
      p('view','展平时空三轴',p.like('5120 × M',a),'wm:451',a,'M = T × (H/2) × (W/2)。');
      return p('view','行轴置前',shape,'wm:451');
    case 'validLength':
      return p('state','保存有效行长度',shape,'wm:452',a,'从每个样本的行轴读取 M，交给容量检查以及各层注意力。');
    case 'patch': {
      if (wan) {
        const ok=p('guard','核对序列容量','max(M) ≤ N','wm:453',[b,c],'超出请求容量时不能补齐。');
        const zeros=p('write','分配补齐行',p.rows('N−M',5120),'wm:455',[a,c,ok],'当 M = N 时这部分为零行。');
        p('join','沿行轴补零',shape,'wm:455-456',[a,zeros]);
        return p('join','沿批次轴合并',shape,'wm:454-457');
      }
      const blank=p('write','分配零表',shape,'hm:677',[a,j]);
      const words=p('write','按索引写图文行',shape,'hm:678',[blank,a,j]);
      const video=p('cast','对齐视觉精度',p.like('dtype(图文)',b),'hm:679',[b,a]);
      const merge=p('write','按索引写视觉行',shape,'hm:679',[words,video,j]);
      const audio=p('cast','对齐音频精度',p.like('dtype(图文)',c),'hm:680',[c,a]);
      return p('write','按索引写音频行',shape,'hm:680',[merge,audio,j]);
    }
    case 'padText':
      p('write','分配文字补齐区',p.rows('512−L',4096),'wm:474-477',a);
      return p('join','接零行并堆叠',shape,'wm:473-478',[a,'i0']);
    case 'textUp':return p('compute','文字升维',shape,'wm:380-381',inputs);
    case 'text':
      p('compute','GELU · tanh 近似',shape,'wm:381',a);
      return p('compute','第二次线性映射',shape,'wm:382');
    case 'poswave': {
      const positions=p('guard','核对三轴形状','N × 3','hm:657-659',a);
      p('guard','核对索引长度','N 个时间与模态标签','hm:660-666',[positions,b]);
      p('cast','坐标转单精度','FP32','hm:96');
      p('compute','逐轴乘逆频率',p.tensor('N × 3 × 16',48,'phase'),'hm:97');
      p('view','拆开三个坐标轴',p.tensor('16 + 16 + 16',48,'phase'),'hm:98');
      p('join','拼合后复制一份',p.rows('N',96),'hm:99-100');
      return p('compute','计算余弦和正弦','两张 N × 96','hm:101');
    }
    case 'video': case 'audio': case 'embed': {
      const line=n.id==='video'?'hm:672':n.id==='audio'?'hm:673':'hm:674';
      const [x,label,lane]=n.id==='video'?[p.video,'视觉',-1]:n.id==='audio'?[p.audio,'音频',1]:[p.words,'图文',0];
      p('cast',label+'对齐权重精度','按权重类型',line,x,'',{lane});
      return p('compute',label+'逐行投影',shape,line,null,'',{lane});
    }
    case 'refined':return p('compute','条件末端 RMSNorm',shape,'hm:319',a);
    case 'time':
      if(wan) {
        p('view','按容量展开时刻','批次 × N','wm:460-461',[a,b],'一维时刻向量才需要广播。',{conditional:true});
        p('view','展平批次与行','每个序列位置','wm:463-464');
        p('cast','时间升至双精度','FP64','wm:18');
        p('compute','与频率作外积',p.tensor('每行 128 个相位',128,'phase'),'wm:21-22');
        p('join','拼合余弦和正弦',p.rows('N',256),'wm:23');
        p('cast','还原行并转单精度',p.rows('N',256),'wm:465-467');
        p('compute','时间第一层',p.tensor('256 → 5120',5120),'wm:384-385');
        p('compute','SiLU',p.rows('N',5120),'wm:385');
        return p('compute','时间第二层',shape,'wm:385');
      }
      p('guard','核对时间向量','I 个不同时刻','hembed:54',a,'按 transformer 入口的 Timesteps 设置，频率偏移为 0。');
      p('compute','生成对数等距频率',p.tensor('128 个频率',128,'phase'),'hembed:56-62');
      p('compute','逐时刻乘频率',p.rows('I',128),'hembed:63-66',['i1',a]);
      p('join','拼合正弦和余弦',p.rows('I',256),'hembed:69');
      p('join','将余弦半部置前',p.rows('I',256),'hembed:72-73',null,'构造时 flip_sin_to_cos=True，256 为偶数，无需补位。');
      p('cast','对齐嵌入精度','按权重类型','hm:686');
      return p('compute','时间第一层',shape,'hembed:1063');
    case 'mod':
      p('compute','SiLU',p.like('每行 '+tree.spec.hidden,a),wan?'wm:386':'hembed:1066',a);
      p('compute','时间投影',wan?p.rows('N',30720):shape,wan?'wm:386':'hembed:1068');
      if (wan) p('view','恢复组轴',shape,'wm:468');
      return;
    case 'adaIndex':
      p('compute','放大时间类别','3i','hm:689',a);
      return p('index','叠加模态标签','3i + m','hm:689',['i0',b]);
    case 'targetV':return p('index','跳过条件速度',p.rows('V',96),'hloop:226-230',inputs);
    case 'nextV': case 'nextA':return sample(ctx);
    default:return decodeInstructions(ctx);
  }
}
