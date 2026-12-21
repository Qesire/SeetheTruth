import { t5Instructions, wanVaeInstructions } from './atlas-instruction-wan.js';
import { antiAlias } from './atlas-instruction-decode.js';
import { qwenInstructions, blockInstructions } from './atlas-instruction-transformer.js';

function audioStage({inputs,put:p,n,shape}) {
  const {row,index}=n.unit;
  const y=p('compute','一维转置卷积',shape,'h3audio:476-477',inputs,
    '时间长度乘 '+row.rate+'，通道数从 '+row.channels[0]+' 降至 '+row.channels[1]+'。三个卷积分支都从这一份结果开始。',{param:row.path});
  let sum;
  // Data parallelism is distinct from the order of the Python for-loop.
  for (const [j,k] of [3,7,11].entries()) {
    const lane=j-1, path='decoder.resblocks.'+(index*3+j);
    let state=p('read','分支 '+(j+1)+' 读取共享输入',p.like('卷积核 '+k,y),'h3audio:479-480',y,
      '每轮重新读取转置卷积的输出，不读前一条分支的结果。',{lane,param:path});
    for (const d of [1,3,5]) {
      const tag='核 '+k+' · 膨胀 '+d;
      antiAlias(p,state,lane,tag);
      const first=p('compute','膨胀卷积',p.like(tag),'h3audio:420',null,'',{lane});
      antiAlias(p,first,lane,'核 '+k+' · 膨胀 1');
      const second=p('compute','一维卷积',p.like('核 '+k+' · 膨胀 1'),'h3audio:421',null,'',{lane});
      state=p('join','本轮残差相加',shape,'h3audio:422',[second,state],'下一轮沿用相加后版本。',{lane});
    }
    sum=j===0?p('state','初始化累加值',p.like('分支 1',state),'h3audio:481',state):
      p('join','累加已完成分支',p.like('已合并 '+(j+1)+' 路',state),'h3audio:481',[sum,state]);
  }
  return p('compute','按分支数取平均',shape,'h3audio:482',sum,'本级输出供下一次转置卷积或末端激活读取。');
}

function groupNorm(p,x,width,src) {
  p('view','交换时间与通道轴',p.channels('b × t × C × h × w',width),'hv:76',x);
  p('move','请求连续布局',p.like('时间轴在前'),'hv:76');
  p('view','逐帧独立成批',p.like('(bt) × C × 1 × h × w'),'hv:77');
  p('compute','沿每帧分 32 组归一化',p.channels(width+' 通道',width),'hv:78');
  p('view','分回时间轴并换位',p.like('b × C × t × h × w'),'hv:79-80');
  p('move','请求连续布局',p.channels(width+' 通道',width),'hv:80');
  return p('compute','SiLU 激活',p.channels(width+' 通道',width),src);
}

function causal(p,x,a,b,src,strides) {
  if (!strides) x=p('write','补齐空间边界',p.channels('四周反射填充',a),'hv:58-62',x);
  p('write','仅在时间左侧补零',p.channels('因果边界',a),'hv:63-64',x);
  return p('compute','三维卷积',p.channels(a+' → '+b,b),'hv:65',null,'调用位置 '+src+'。时间和空间步幅分别为 '+(strides||[1,1]).join('、')+'。');
}

function encoder({n,inputs,put:p,shape}) {
  const {index,row}=n.unit;
  const [a,b]=row.channels, [x]=inputs;
  switch(index) {
    case 0: {
      const stats=inputs[1];
      p('cast','像素转单精度','FP32','hen:132',x);
      const scaled=p('compute','缩放像素',p.like('x / 255'),'hen:132');
      p('compute','逐通道标准化',p.like('(x − μ) / std',scaled),'hen:132',[scaled,stats]);
      p('cast','匹配编码器参数','按权重精度','hv:873');
      p('guard','单帧直入编码器',p.like('跳过时间填充'),'hv:785-788',null,'每次只编码一张图像，时间轴长度为 1。');
      const tile=p('index','按需取空间分片',p.like('逐行逐列'),'hv:723-739',null,'关闭分片时直接使用完整平面。',{conditional:true});
      return causal(p,tile,a,b,'hv:272');
    }
    case 17:return groupNorm(p,x,a,'hv:275');
    case 18:return causal(p,x,a,b,'hv:276');
    case 19: {
      p('compute','量化前逐点投影',p.channels('48 → 48',48),'hv:721-739',x,'每片执行一次投影。',{param:row.path});
      p('join','垂直与水平混合',p.like('相邻片重叠区'),'hv:709-712',null,'开启分片时，先混合上方，再处理左侧。',{conditional:true});
      p('join','裁去重复边并拼接',p.like('先拼列，再拼行'),'hv:713-719',null,'没有分片时跳过。',{conditional:true});
      const posterior=p('call','建立对角高斯后验',p.tensor('24 均值 + 24 对数方差',24,'bank'),'hv:878');
      const seed=p('state','初始化专用生成器','encode_seed','hen:134',[]);
      p('compute','从后验采样',p.channels('24 通道',24),'hen:134',[posterior,seed]);
      p('cast','先转半精度','FP16','hen:135');
      p('cast','回到单精度','FP32','hen:135');
      const host=p('move','潜变量送回主机',p.like('CPU'),'hen:135');
      const stats=p('read','取起始时准备的统计量','μ · std','hen:136',inputs[1]);
      return p('compute','标准化参考潜变量',shape,'hen:136',[host,stats]);
    }
    default: {
      if (row.strides) {
        const y=p('write','补右侧和下侧',p.channels('各 1 像素',a),'hv:156-158',x);
        return causal(p,y,a,b,'hv:159',row.strides);
      }
      const skip=p('state','暂存旁路输入',p.channels(a+' 通道',a),'hv:119',x,'先保存引用，换宽投影留到主路完成之后。',{lane:-1});
      const h=causal(p,groupNorm(p,x,a,'hv:120'),a,b,'hv:121');
      const z=causal(p,groupNorm(p,h,b,'hv:122'),b,b,'hv:123');
      const residual=a===b?skip:p('compute','旁路投影',p.channels(a+' → '+b,b),'hv:124-125',skip,'',{lane:-1});
      return p('join','合并两路',shape,'hv:126',[residual,z]);
    }
  }
}

export function stackInstructions(ctx) {
  const stack=ctx.n.unit.stack;
  if (ctx.wan) return stack==='t5'?t5Instructions(ctx):wanVaeInstructions(ctx);
  switch(stack) {
    case 'vae':return encoder(ctx);
    case 'vision':case 'language':return qwenInstructions(ctx);
    case 'decoder':case 'refine':return blockInstructions(ctx);
    case 'amp':return audioStage(ctx);
    default:throw Error('未知侧栈 '+stack);
  }
}
