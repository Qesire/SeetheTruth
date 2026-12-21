import { outputPort, readPort } from './atlas-tensors.js';

// A fit test compares the replacement with the actual input slot, NOT the
// receiver's output. Matching geometry is necessary but does not establish
// compatible values, a trained map, a reachable edge or a valid experiment.
export function comparePorts(a,b) {
  if (a.key===b.key) return { status:'same', message:'轴名、顺序和长度一致。仍需核对行地址、数值含义和依赖次序。' };
  if (a.width && b.width && a.width!==b.width)
    return { status:'width', message:'输入宽度需要 '+b.width+'，当前为 '+a.width+'，相差 '+Math.abs(b.width-a.width)+'。须先匹配特征或通道。' };
  if (a.width && a.width===b.width && a.kind!==b.kind && [a.kind,b.kind].every(k=>['rows','heads'].includes(k))
    && a.axes[0][1]===b.axes[0][1])
    return { status:'reshape', message:'每行元素总数相同。头轴与头内轴需要显式拆分或合并。' };
  return { status:'axes', message:'行集合、轴次序或端口类型不一致。请先核对位置和索引。' };
}

function describe(tree,from,to) {
  const wan=tree.model==='wan', {heads:h,hidden:d,ffnWidth:f}=tree.spec;
  const n=tree.records.get(to);
  if (from==='tokenize') return to==='t50'?'取词号查表，S 个位置各得到一行。':'掩码和词号沿同一条 S 轴对齐，保留到全部 24 层读完。';
  if (from==='t5Lengths') return '只在文字编码完成后用 L 截取有效行，不能提前移除补齐位置。';
  if (from==='visionMap') return 'P 个视觉位置共用一次生成的行界与旋转表。1152 ÷ 16 = 72，逐头按 72 维对齐。';
  if (from==='languageMap') return '同一张掩码和旋转表传入 64 层。查询有 64 个头，键和值各 8 个头，每头宽 128。';
  if (from==='vaeStats') return to==='vae0'?'RGB 的 3 组像素统计量按通道广播。':'采样后有 24 个潜通道，沿每个通道使用自己的均值和标准差。';
  if (from==='videoAngles') return '36 层共享这对相位表。每头只旋转前 48 维，后 16 维保持原值。';
  if (n.jump) return n.jump.unit==='step' ? '折叠一次预测。输入条件保持不变，目标在末端按各自的时钟更新。' : '本层输入与写回都保留 N 行，残差宽度为 '+d+'。';
  if (n.unit) {
    const {stack,row}=n.unit;
    if (stack==='amp') return '每声道的时间长度乘 '+row.rate+'，通道数从 '+row.channels[0]+' 变为 '+row.channels[1]+'。U 是每声道原始潜序列长度。';
    if (to==='vae19' && !wan) return '48 个后验参数拆成 24 个均值和 24 个对数方差。采样后交出 24 个通道。';
    if (stack==='decoder') return '每块含 B 个潜体素和 5 个附加位置。投影回像素前去掉附加位置。';
    if (stack==='vision') return 'P 是视觉分块行数，每行 1152 维，合并前保持原行号。';
    if (stack==='language') return 'C 是图文序列行数。第 50 层输出与末层输出同形，条件口只取前者。';
    if (stack==='t5') return row.kind==='slice' ? '从 S 个编码位置取 L 个有效位置，保留每行 4096 维。' : 'S 是文字编码序列长度，每行 4096 维。';
    if (stack==='refine') return 'C 个图文条件位置在精炼时保持顺序，宽度为 5376。';
    if (!wan && stack==='vae') return '每次独立编码一幅关键帧，时间长度保持 1。空间四次减半，最终高、宽各缩到原来的 1/16。';
    if (wan && (stack==='vae'||stack==='decode')) return '按整段视频计帧。首片保留一帧，其余每四帧对应一个潜帧，F = 4T − 3。空间缩放三级，时间只变两次。';
    return 'T、H、W 分别表示时间、高、宽。下标区分网格尺度，通道数沿第一轴读取。';
  }
  switch(to) {
    case 'concat': return '沿通道拼合，时间、高、宽须完全对齐。掩码占 4 个通道，两个潜视频各占 16 个。';
    case 'patchConv': return '先取 1 × 2 × 2 个位置。每块 36 × 4 = 144 个数，经卷积得到 5120 维。';
    case 'patchRows': return '展平网格得到 M = T × (H/2) × (W/2) 个有效行，每行 5120 维。';
    case 'patch': return wan ? 'M 是有效行数，N 是请求容量。每行 5120 维，补零只增加行数。'
      : 'N = C + R + A + V。按原索引装入图文、参考、音频、视频四组行，每行 5376 维。';
    case 'padText': return 'L 是有效文字行数。补至 512 行，特征轴仍为 4096。';
    case 'video': return '关键帧 R 行和目标视频 V 行均有 96 维，使用同一个投影，行集合仍可区分。';
    case 'audio': return 'A 为两个声道的总行数，每个时间点各有一个 32 维向量。';
    case 'reference': case 'vrows': return '每个 1 × 2 × 2 的潜空间块有 24 × 4 = 96 个数，分块时保持位置顺序。';
    case 'anoise': case 'arows': return 'U 是每声道的潜序列长度。左声道接右声道，A = 2U，行内 32 维不变。';
    case 'conditioning': return '4 通道掩码排在 16 通道参考之前。20 个通道在本次请求中保留，供各轮读取。';
    case 'embed': return 'C 个图文位置分别从 5120 维映射到联合主干的 5376 维。';
    case 'time': case 'mod': return wan ? '基础时间向量按视频行展开，产生六组 5120 维调制向量。' : 'I 是不同噪声时刻的数量。每个时刻经过 256 → 5376 → 2688，末项供主干和输出头共享。';
    case 'params': return wan ? '每个位置有两套平移、缩放与门值。各自的特征轴和残差对齐。' : '每个时刻 2688 → 96768 = 3 × 6 × 5376。按时间和模态选择六组向量。';
    case 'q': case 'k': case 'v': return '每行 '+d+' → '+(128*h)+'。随后拆成 '+h+' 个头，每头 128 维。';
    case 'qheads': case 'kheads': case 'vheads': return h+' × 128 = '+(h*128)+'。拆头改变轴的组织，行次序与每行元素数保持不变。';
    case 'qnorm': case 'knorm': return wan ? '先归一化 5120 维，再拆成 40 个头。' : '先拆成 56 个头，每头单独归一化 128 维。';
    case 'qrope': case 'krope': return wan ? '按原视频坐标旋转头内通道，保持 40 个头、每头 128 维。' : '每个头前 96 维按三轴坐标成对旋转，后 32 维原样保留。';
    case 'crossk': case 'crossv': return '512 个文字位置各有 40 个头。视频查询的行数 N 独立于文字长度。';
    case 'qPacked': return '查询保留 N 行。按样本数汇总为 ΣN 行，每行有 40 个头，每头 128 维。';
    case 'kPacked':case 'vPacked': return '按相同的有效长度 M 截取 K 和 V，M ≤ N。汇总为 ΣM 行，宽度与头数不变。';
    case 'scores': case 'crossscores': return '逐头对齐 128 维，沿这条轴求和。保留查询轴和键轴。'+(wan&&to==='scores'?'每头 N 行查询读取 M 行有效键。':'');
    case 'context': case 'crosscontext': return '权重列与值行一一对应，沿键轴求和，结果保留查询位置和头内的 128 维。';
    case 'scaled': case 'crossscaled': case 'prob': case 'crossprob': return '逐头保留查询和键两个轴。归一化沿键轴进行。矩阵表示逻辑关系，融合执行可省去整表。';
    case 'out': case 'crossout': return h+' × 128 = '+(h*128)+'，合头后通过输出投影回到 '+d+' 维，才能写回残差。';
    case 'up': case 'glu': case 'act': case 'silu': case 'down': return '前馈在每个位置独立执行。中间宽度 '+f+'，下投影回到 '+d+' 维。';
    case 'afterSelf': case 'afterCross': case 'afterFFN': return '逐元素相加。两侧都要对齐 N 个位置及每个位置的 '+d+' 个通道。';
    case 'vout': return wan ? '64 = 16 × 1 × 2 × 2。只把有效块还原为 16 通道的潜网格。' : '按视觉索引从 N 行中取回关键帧和目标视频，宽度仍为 96。';
    case 'targetV': return '去掉 R 行关键帧条件，留下 V 行视频目标。旧目标和速度须同形、同序。';
    case 'aout': return '按音频索引抽取 A 个位置，保持左右声道顺序。';
    case 'nextV': case 'nextA': return '更新时逐元素对齐旧目标和预测速度。网格只提供对应步长。';
    case 'unpack': return '96 维行拆回 4 个 24 通道体素。还原后按通道、帧、高、宽排列。';
    case 'videoIn': return '每块 B 个潜体素投影后附加 4 个寄存位置和 1 个零位置。';
    case 'mono': return '从 A = 2U 个位置拆回左右声道，随后把 32 维特征轴移到时间轴之前。';
    case 'wave':return '两个声道分别解码。每个样本有一条波形，长度为 800U。';
    case 'stereo':return '交换批次轴和声道轴。2 个单声道样本还原为 1 个双声道样本，时间长度不变。';
    case 'delivery':return '画面、波形和采样率分别交付。保存期跨过音频解码并不意味着两种时钟自动同步。';
    default: return wan ? 'N 为视频序列位置数。有效块按原地址取回，共享的批次轴略去。' : 'N 为联合序列的位置数，含图文、参考、音频与视频。共享的批次轴略去。';
  }
}

export function alignmentFor(tree,from,to,trial='') {
  const expected=readPort(tree,from,to);
  const actual=trial?outputPort(tree,trial):expected;
  const result=outputPort(tree,to);
  const match=comparePorts(actual,expected);
  return { from,to,trial,expected,actual,result,match,description:trial?match.message:describe(tree,from,to) };
}

export function inputPairs(tree,n) {
  const inner=new Set(n.group?n.children:[n.id]);
  const seen=new Set();
  const pairs=[];
  for (const id of inner) for (const read of tree.records.get(id).reads) {
    if (inner.has(read)) continue;
    const name=read+'@'+outputPort(tree,read,id).key;
    if (seen.has(name)) continue;
    seen.add(name);
    pairs.push([read,id]);
  }
  return pairs;
}
