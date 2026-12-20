import { attentionInstructions } from './atlas-instruction-attention.js';
import { boundaryInstructions } from './atlas-instruction-io.js';

function normalization(wan,x,width,source,p) {
  if (!wan) return p('compute','RMSNorm',width,source,x,'按位置独立读取 RMSNorm 权重和稳定项。');
  const fp=p('cast','单精度输入','FP32','wm:98',x);
  const normalized=p('compute','LayerNorm',width,source,fp,'沿每个位置的全部隐藏通道计算。');
  return p('cast','恢复输入精度',width,'wm:98',[normalized,x]);
}

export function modelInstructions(ctx) {
  const {tree,wan,n,site,inputs,put:p,shape}=ctx;
  const id=n.id, [a,b,c]=inputs, d=tree.spec.hidden;
  if (['qkv','crossQkv','attend','crossAttend'].includes(site.key)) return attentionInstructions(ctx);
  switch(id) {
    case 'residual':
      return p('read','接收层输入',shape,wan?'wm:489-490':'hm:691-697',a,
        '这是进入本层时已经可用的值。分支读取旧版，写回才建立新版本。');
    case 'params':
      if (wan) {
        const offset=p('view','扩展层参数',p.tensor('1 × 1 × 6 × 5120',5120,'bank'),'wm:239',[],'为本层学习的六组向量补批次轴。',{param:'modulation'});
        p('join','逐行加时间表',p.tensor('N × 6 × 5120',5120,'bank'),'wm:239',[a,offset]);
        return p('split','沿组轴拆分','6 组 · 每组 5120','wm:239-240');
      }
      p('compute','激活时间嵌入',p.rows('I',2688),'hm:130',a);
      p('cast','对齐本层权重','dtype(linear)','hm:130');
      p('compute','调制线性映射',p.rows('I',96768),'hm:123-130',null,'96768 = 3 × 6 × 5376。',{param:'adaln_proj.linear'});
      p('view','合并时间与模态',p.rows('3I',32256),'hm:131');
      return p('split','取六张参数表','6 组 · 3I × 5376','hm:132');
    case 'norm': case 'norm2': case 'ln3': {
      const second=id==='norm2';
      const held=wan?a:p('state','保留残差引用',shape,second?'hm:368':'hm:360',a,'赋值保留原张量引用，未调用 clone。');
      return normalization(wan,held,shape,wan?(id==='ln3'?'wm:251':second?'wm:253':'wm:244'):second?'hm:369':'hm:361',p);
    }
    case 'conditioned': case 'affine': {
      const ff=id==='affine';
      const line=wan?(ff?'wm:253':'wm:244'):(ff?'hm:370-372':'hm:362-364');
      const x=wan?p('cast','升至单精度','FP32',line,a):a;
      const idx=wan?[b]:[b,c];
      const scale=p(wan?'view':'index',wan?'移除缩放单轴':'逐行查缩放',shape,line,idx);
      const one=p('compute','平移缩放因子',p.like('1 + scale',scale),line,scale);
      const scaled=p('compute','逐通道相乘',shape,line,[x,one]);
      const shift=p(wan?'view':'index',wan?'移除偏移单轴':'逐行查偏移',shape,line,idx);
      return p('join','加上偏移',shape,line,[scaled,shift]);
    }
    case 'out': case 'crossout': {
      const cross=id==='crossout';
      p('view','合并头与头内轴',p.rows('N',tree.spec.heads*128),wan?(cross?'wm:178':'wm:153'):'hm:209',a);
      if (!wan) p('cast','恢复 Q 的类型','dtype(Q)','hm:209');
      p('compute','输出投影',shape,wan?(cross?'wm:179':'wm:154'):'hm:210',null,
        '将拼接后的向量映射到残差宽度。',{param:wan?(cross?'cross_attn.o':'self_attn.o'):'attn.to_out.0'});
      if (!wan) p('call','通过零概率丢弃层','Dropout(0)','hm:211',null,'模块声明见同文件第 238 行。这里配置为恒等路径。');
      return;
    }
    case 'gate': case 'ffgate': {
      const ff=id==='ffgate';
      const line=wan?(ff?'wm:255':'wm:247'):ff?'hm:374':'hm:366';
      const g=p(wan?'view':'index',wan?'取出门向量':'逐行索引门',shape,line,wan?[b]:[b,c]);
      return p('compute','按通道门控',shape,line,[a,g]);
    }
    case 'afterSelf': case 'afterCross': case 'afterFFN': {
      const src=wan?({afterSelf:'wm:247',afterCross:'wm:251',afterFFN:'wm:255'})[id]:id==='afterSelf'?'hm:366':'hm:374';
      return p('join','建立新残差',shape,src,inputs,'读取旁路的旧版本，与本分支逐元素相加。赋值改变后续读者的来源。');
    }
    case 'up': {
      if (wan) return p('compute','扩展特征轴',shape,'wm:212-213',a,'逐行投影。',{param:'ffn.0'});
      const z=p('compute','合并值和门的投影',p.rows('N',28672),'swiglu:140-144',a,'一次线性映射同时产生两份中间特征。',{param:'ff.net.0.proj'});
      p.fork('取值分支',p.rows('N',14336),'swiglu:145',z,'一次 chunk 的前半。',-1);
      p.bindOutput('up');
      p.fork('取门分支',p.rows('N',14336),'swiglu:145',z,'同一次 chunk 的后半，与值分支同高。',1,true);
      p.bindOutput('glu');
      return;
    }
    case 'silu': return p('compute','激活内部门',shape,'swiglu:146',a);
    case 'act': return p('compute',wan?'GELU · tanh 近似':'值乘激活后的门',shape,wan?'wm:213':'swiglu:146',inputs);
    case 'down':
      if (!wan) p('call','通过丢弃层',p.like('推理恒等路径',a),'ffimpl:1727-1747',a);
      return p('compute','还原残差宽度',shape,wan?'wm:214':'ffimpl:1727-1747',null,'沿最后一轴投影。',{param:wan?'ffn.2':'ff.net.2'});
    case 'final': {
      // The two output modulations are computed BEFORE normalizing the trunk.
      const t=p.input(wan?'time':'mod','scale');
      let z;
      if (wan) {
        z=p('view','补单轴',p.tensor('N × 1 × 5120',5120,'bank'),'wm:287',t);
        z=p('compute','加输出头参数',p.tensor('N × 2 × 5120',5120,'bank'),'wm:287',z,'输出头有自己的两组参数。',{param:'head.modulation'});
      } else {
        z=p('compute','激活时间表',p.rows('I',2688),'hm:153',t);
        z=p('cast','对齐输出头权重','dtype(linear)','hm:153',z);
        z=p('compute','投影缩放与偏移',p.rows('I',10752),'hm:153',z,'只查时间，不再乘模态数。',{param:'norm_out.linear'});
      }
      p.head=p('split','拆成偏移和缩放',p.tensor('2 组 × '+d,d,'bank'),wan?'wm:287':'hm:153',z);
      return normalization(wan,a,shape,wan?'wm:290':'hm:155',p);
    }
    case 'scale': {
      const line=wan?'wm:290':'hm:156-158';
      const idx=wan?[p.head]:[p.head,c];
      const weight=p(wan?'view':'index','取缩放向量',shape,line,idx);
      const scaled=p('compute','乘以 1 + scale',shape,line,[a,weight]);
      const bias=p(wan?'view':'index','取偏移向量',shape,line,idx);
      p('join','加上偏移',shape,line,[scaled,bias]);
      if (!wan) p('cast','对齐输出精度','dtype(proj_out)','hm:702');
      return;
    }
    case 'vhead': case 'ahead': return p('compute',id==='vhead'?'全行视频投影':'全行音频投影',shape,
      wan?'wm:289-290':id==='vhead'?'hm:703':'hm:704',a,'先做全行投影，再取有效位置。',{param:wan?'head.head':id==='vhead'?'proj_out':'audio_proj_out'});
    case 'vout': case 'aout':
      if (!wan) return p('index',id==='vout'?'按视觉索引取行':'按音频索引取行',shape,id==='vout'?'hm:703':'hm:704',inputs);
      p('index','截取有效块',p.rows('有效行',64),'wm:517-518',[a,b]);
      p('view','拆为时空与通道',p.channels('网格 × 1 × 2 × 2 × 16',16),'wm:518');
      p('view','通道置前',p.channels('fhwpqrc → cfphqwr',16),'wm:519');
      p('view','合并相邻空间轴',shape,'wm:520-521');
      return p('cast','视频速度转单精度','FP32','wm:496-497');
    default: return boundaryInstructions(ctx);
  }
}
