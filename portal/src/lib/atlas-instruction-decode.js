// Reconstruct both layouts before either H3 decoder is run.
export function decodeInstructions({wan,n,inputs,put:p,shape}) {
  const [x]=inputs, option={conditional:true};
  switch(n.id) {
    case 'unpack':
      p('index','切去参考前缀',p.rows('V',96),'hdec:107',x);
      p('view','恢复块内轴',p.channels('24 × 1 × 2 × 2',24),'hdec:108-117');
      p('view','块内轴与网格交错',p.like('通道在前'),'hdec:118');
      p('view','合并相邻坐标',shape,'hdec:119-121');
      return p('move','请求连续布局',shape,'hdec:121');
    case 'mono':
      p('index','取双声道目标行',p.rows('2U',32),'hdec:124',x,'此路径不附加参考音频，前缀长度为零。');
      p('view','拆出声道轴',p.tensor('2 × U × 32',32,'audio'),'hdec:125');
      p('view','时间轴置后',shape,'hdec:126');
      return p('move','请求连续布局',shape,'hdec:126');
    case 'videoIn': {
      const mean=p('read','读取潜视频统计量','均值 · 标准差','hdec:186-187',[]);
      p('compute','还原潜视频',p.like('z × std + μ',x),'hdec:188',[x,mean]);
      const z=p('cast','匹配后量化卷积','按参数类型','hv:899-903');
      const size=p('index','计算分段和尾长','潜帧数 · 丢弃量','hv:812-819',z);
      const end=p('index','取最后一帧',p.like('末尾 1 帧',z),'hv:821',z,'',option);
      const pad=p('move','重复末帧',p.like('补足一个分段',z),'hv:821',[end,size],'repeat 生成副本。',option);
      const all=p('join','将补帧接到末尾',p.like('沿时间轴',z),'hv:820-821',[z,pad],'长度恰好对齐时跳过。',option);
      p('index','取带重叠的时间段',p.like('分段长 + 重叠量',z),'hv:825-827',[all,size]);
      p('index','按潜网格取空间片',p.like('按行再按列'),'hv:752-770',null,'只在开启空间分块时执行。以下解码栈在每个时间段的每个空间片上调用。',option);
      p('compute','后量化投影',p.channels('24 → 24',24),'hv:746-771',null,'未分片时直接处理整个时间段。',{param:'vae.post_quant_conv'});
      p('view','通道置后并展平',p.rows('B',24),'hv:452-454',null,'B 表示本次分片内的时空网格数，省略批次维。');
      const rows=p('compute','逐行投影',p.rows('B',2048),'hv:455');
      const registers=p('cast','展开寄存行',p.rows(4,2048),'hv:459',rows,'匹配主序列精度。',{param:'register_tokens'});
      const cls=p('write','分配零向量',p.rows(1,2048),'hv:460',rows);
      return p('join','接在网格行之后',shape,'hv:461',[rows,registers,cls]);
    }
    case 'videoAngles': {
      const axes=p('compute','归一化网格中心','t · h · w','hv:463-466',x,'根据当前解码片的网格尺寸逐轴计算。');
      p('view','枚举三维坐标','B × 3','hv:467-468',axes);
      p('join','为附加行补零','(B+5) × 3','hv:469-470');
      p('compute','三轴相位乘 2π',p.tensor('每轴 8 个频率',24,'phase'),'hv:294');
      p('view','合并三轴',p.tensor('每行 24 维',24,'phase'),'hv:295');
      p('move','复制相位并扩头轴',p.tensor('每行 48 维',48,'phase'),'hv:295');
      return p('compute','计算余弦和正弦',shape,'hv:296',null,'36 个块沿用同一份旋转相位，附加行保留到最终投影之后。');
    }
    case 'pixels': {
      p('compute','末端 LayerNorm',p.rows('B+5',2048),'hv:480',x);
      p('cast','匹配输出权重','按参数类型','hv:480');
      p('compute','映射像素块',p.rows('B+5',3072),'hv:481');
      p('index','截去寄存行和零行',p.rows('B',3072),'hv:482');
      p('view','展开像素块',p.channels('3 × 4 × 16 × 16',3),'hv:484-494');
      p('view','局部轴与网格交错',p.like('通道在前'),'hv:495');
      p('move','请求连续布局',p.like('局部像素'),'hv:495');
      p('view','合并各对坐标',p.like('片内 RGB'),'hv:496-502');
      p('join','先纵后横混合',p.like('重叠边缘'),'hv:706-712',null,'开启分片且存在上方或左侧邻片时混合。',option);
      p('join','裁重叠并逐行拼接',p.like('完整空间平面'),'hv:713-719',null,'整幅解码时跳过。',option);
      const chunk=p('index','分段并去除前填充',p.like('时间分片'),'hv:828-831');
      const carry=p('read','读取上段尾帧',p.channels('时间重叠区',3),'hv:832-834',[],'仅在上一段保留了重叠区时读取。',option);
      const body=p('join','时间交叠渐变',p.like('本段主体',chunk),'hv:832-835',[chunk,carry],'第一段直接追加，无需混合。');
      const tail=p('state','保留本段尾部',p.like('传给下一段',chunk),'hv:836-839',chunk,'末段收回保留的尾部。',option);
      p('join','沿时间拼接',p.like('RGB 时间序列',body),'hv:838-841',[body,tail]);
      return p('index','裁掉补齐帧',shape,'hv:845-852',null,'根据潜帧补齐量和块内尾长换算。',option);
    }
    case 'rgb': {
      if (wan) {
        p('state','释放中间引用','latent · 调度器','wpipe:423-424',x,'主进程先取得已裁幅视频，随后释放采样期间的临时引用。');
        p('call','等待设备与进程','同步与屏障','wpipe:425-429',null,'卸载时同步 GPU，多进程且已初始化时执行屏障。',option);
        return p('write','主进程交付视频',shape,'wpipe:431',[x,'i1']);
      }
      const stat=p('read','读取 RGB 统计量','均值 · 标准差','hdec:191-192',[]);
      const f=p('cast','像素转单精度','FP32','hdec:193',x);
      p('compute','还原像素',p.like('x × std + μ',f),'hdec:193',[f,stat]);
      p('compute','裁到显示范围',p.like('[0, 1]'),'hdec:193');
      return p('write','按输出类型交付',shape,'hdec:194-196',null,'形状标记解码张量。后处理还可返回帧列表或 NumPy 数组。');
    }
    case 'audioIn': {
      const stat=p('read','读取声道统计量','均值 · 标准差','hdec:247-248',[]);
      p('compute','还原音频潜变量',p.like('z × std + μ',x),'hdec:249',[x,stat]);
      p('guard','核对输入秩',p.like('2 × 32 × U'),'h3audio:639-642');
      p('cast','匹配解码器精度','按参数类型','h3audio:644-645');
      p('compute','投影到解码宽度',p.tensor('2 × 2048 × U',2048,'audio'),'h3audio:645');
      return p('compute','入口一维卷积',shape,'h3audio:474');
    }
    case 'wave':
      antiAlias(p,x,0,'末端');
      p('compute','波形输出卷积',shape,'h3audio:485');
      p('compute','裁到波形范围',p.like('[−1, 1]'),'h3audio:486');
      return p('cast','恢复单精度','2 × 1 × 800U','h3audio:646-647',null,'FP32 时无需转换。单例维在下一级交换。',option);
    case 'stereo':
      p('cast','交付单精度','2 × 1 × 800U','hdec:252',x);
      p('view','将声道置于批次后',shape,'hdec:252');
      return p('write','保存立体声波形',shape,'hdec:252',null,'原先的两个批次项成为一条记录的两个声道。');
    case 'sampleRate':
      p('read','读取组件采样率',shape,'hdec:253',[],'从组件配置取值。',{param:'audio_sampling_rate'});
      return p('write','保存采样率',shape,'hdec:253');
    case 'delivery':
      p('state','更新返回状态',shape,'hdec:255',inputs,'音频和采样率写入同一状态，画面在视频解码结束时已写入。');
      return p('write','交付音画',shape,'hdec:256',null,'输出字段见 modular_blocks_minimax_h3.py 第 646 至 654 行。这里交付状态引用，无需复制或拼接两种模态。');
    default: throw Error('没有登记微观操作 '+n.id);
  }
}

export function antiAlias(p,x,lane,tag) {
  p('compute','上采样滤波',p.like(tag,x),'h3audio:217',x,'',{lane});
  p('compute','SnakeBeta',p.like(tag),'h3audio:218',null,'',{lane});
  return p('compute','低通再降采样',p.like(tag),'h3audio:219',null,'',{lane});
}
