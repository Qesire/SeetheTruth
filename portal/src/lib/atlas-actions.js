// Captions describe an operation. The formula/shape and the original
// implementation detail remain separate and are retained in SVG exports.
const common = {
  prompt:'读取描述场景的提示词。', image:'读取请求给定的画面。', canvas:'由画幅与时长确定网格。', grid:'排出各步的去噪时刻。',
  encode:'把文字与画面编码为条件。', entry:'把本步状态装配成输入行。', vae:'将给定画面压入潜空间。',
  prior:'由已有预测推进到本步。', before:'前序层把状态传到本层。', after:'后续层继续更新各行。', later:'后续预测继续推进潜状态。',
  residual:'保留本层输入供残差相加。', params:'为两个分支取出调制参数。', conditioned:'按通道缩放并平移各行。',
  q:'把输入行投影成查询。', k:'把输入行投影成键。', v:'把输入行投影成值。',
  qheads:'把查询拆成多个头。', kheads:'把键拆成多个头。', vheads:'把值拆成多个头。',
  qrope:'按原坐标旋转查询。', krope:'按原坐标旋转键。',
  scores:'让查询逐个与键做点积。', scaled:'将分数除以头宽的平方根。',
  context:'按权重求值向量的和。', out:'合并各头并投影回主干。',
  gate:'用门值控制本次写入量。', afterSelf:'将注意力增量加回原行。',
  write:'逐行混合通道并写回残差。', affine:'对归一化结果施加调制。',
  down:'把中间特征投回原宽度。', ffgate:'按通道调节前馈增量。', afterFFN:'将前馈增量加回旧状态。',
  scale:'按当前时间缩放并平移。', vhead:'将行特征投影为视频速度。',
  nextV:'用速度和步长更新潜视频。', decode:'将潜视频解码为像素帧。', rgb:'保存解码后的视频帧。',
};
const wan = {
  noise:'采样视频的初始噪声。', mask:'用掩码标出已知帧。', tokenize:'将提示词切分并编号。',
  t5Lengths:'统计每个样本的有效词数。', t5:'让每个词读入上下文。', pad:'在首帧后补入零帧。',
  conditioning:'合并掩码和首帧潜变量。', clock:'按噪声水平选取专家。', freqs:'将旋转表移到输入设备。',
  concat:'沿通道拼接视频和条件。', patchConv:'用卷积将视频块映射成行。', position:'记录展平前的三轴尺寸。',
  patchRows:'按时空顺序排成序列。', validLength:'数出每个样本的有效行。', patch:'按容量补齐视频行。',
  padText:'为缺少的文字行补零。', textUp:'让当前专家映射文字行。', text:'激活后投影成文本条件。',
  time:'将去噪时刻编码成向量。', mod:'从时间向量生成六组调制。',
  attention:'让视频行相互读取信息。', norm:'各行减去均值再标准化。', qnorm:'将整行查询归一化。', knorm:'将整行键归一化。',
  qPacked:'汇集全部查询行。', kPacked:'仅保留有效键行。', vPacked:'按键的顺序取有效值。',
  prob:'对每行有效键分配权重。', cross:'让视频行读取外部文字。', ln3:'将新的视频行归一化。',
  crossq:'用视频行生成查询。', crossk:'用文字行生成键。', crossv:'用文字行生成值。',
  crossscores:'将视频查询与文本键点积。', crossscaled:'将分数除以头宽的平方根。',
  crossprob:'在文本键之间分配权重。', crosscontext:'按权重加总文字值向量。', crossout:'把各头读出投回视频空间。',
  afterCross:'把文字更新直接加回视频。', norm2:'对写回后的行做标准化。',
  up:'把行特征映射到更宽的层。', act:'逐元素施加平滑激活。', head:'将末层视频行转成速度。',
  final:'将输出前的各行标准化。', vout:'将有效行还原为速度网格。',
};
const h3 = {
  prepareText:'为文字和画面安排占位。', qwenInputs:'整理词号和图像张量。', wordRows:'按词号查出初始嵌入。',
  visionPatch:'把画面切成视觉块。', visionMap:'为视觉块生成旋转相位。', vision:'让视觉块相互读取。', merge:'把邻近图块合成视觉行。',
  language:'让图文行按因果顺序更新。', tokens:'把图像特征填入占位行。', languageMap:'为图文行生成旋转相位。',
  tap0:'将视觉特征加回图像行。', tap1:'将视觉特征加回图像行。', tap2:'将视觉特征加回图像行。',
  finalText:'对图文末层输出归一化。', condition:'取第 50 层的图文特征。', textTags:'保留各行的模态标签。',
  framePixels:'按编码器要求重排像素轴。', vaeStats:'准备像素与潜通道统计量。', layout:'对齐视频网格和声道长度。',
  position:'逐行登记坐标和模态。', refNoise:'给参考潜变量加一次噪声。', reference:'把参考帧拆成条件行。',
  initial:'为两种生成目标准备初值。', vnoise:'采样目标视频的初始噪声。', vrows:'把潜视频切块排成行。',
  anoise:'为左右声道生成噪声。', arows:'按先左后右排列声道行。', noise:'把两路噪声装入初始状态。',
  clock:'分别读取音画去噪时刻。', poswave:'把三轴坐标变成旋转相位。',
  embed:'将图文条件投到主干宽度。', refine:'用两层网络细化图文条件。', refined:'将精炼后的条件归一化。',
  video:'将两类视觉行映到同宽。', audio:'将音频行映到主干宽度。', patch:'按原索引装入各类行。',
  time:'将各个去噪时刻编码。', mod:'为每个时刻生成共享嵌入。', adaIndex:'按时间与模态生成行索引。',
  attention:'让音画与条件共同读取。', norm:'逐行做均方根归一化。', qnorm:'逐头归一化查询。', knorm:'逐头归一化键。',
  prob:'用同一分母归一化各路分数。', norm2:'将写回结果逐行归一化。', up:'投影并取出值分支。',
  glu:'从同次投影中取出门。', silu:'对门分支逐元素激活。', act:'让激活后的门乘上值。',
  head:'分别预测音频和视频速度。', final:'按均方根归一化末层各行。', ahead:'把行特征投影为音频速度。',
  vout:'按视觉索引提取速度行。', aout:'取出目标音频的速度。', targetV:'剔除关键帧的速度行。', nextA:'用速度与步长更新潜音频。',
  unpack:'将目标行拼回潜视频网格。', videoIn:'把潜视频映入解码器。', videoAngles:'为解码分片生成旋转表。',
  decoder:'让各块交换重建信息。', pixels:'将输出块拼成完整画面。', sound:'分别重建左右声道波形。',
  mono:'把两路声音拆成单声道。', audioIn:'将各声道投到解码宽度。', amp:'逐级提高波形采样密度。',
  wave:'为每个声道生成波形。', stereo:'按左右次序合成立体声。', sampleRate:'读取并记录输出采样率。', delivery:'将视频和立体声一起交付。',
};

const unitActions = {
  t5:'让文字行读取上下文。', vision:'融合其他图块的视觉信息。', language:'让每行读取可见的上文。',
  refine:'更新图文条件的行特征。', decoder:'在解码网格中交换信息。', amp:'提高声道的时间分辨率。',
};
function stacked(n, model) {
  const {index,stack}=n.unit;
  if(stack==='t5') {
    if(!index) return '按词号查出嵌入向量。';
    if(index===25) return '归一化编码后的文字行。';
    if(index===26) return '按有效长度截取文字行。';
  }
  if (unitActions[stack]) return unitActions[stack];
  if (/残差|ResNet/.test(n.label)) return '将卷积分支加回旁路。';
  if (/注意力/.test(n.label)) return '让同帧像素相互读取。';
  if (/时空上采样/.test(n.label)) return '加密时间与空间网格。';
  if (/上采样/.test(n.label)) return '放大每帧的空间网格。';
  if (/时空降采样/.test(n.label)) return '压缩时间与空间网格。';
  if (/降采样/.test(n.label)) return '缩小特征网格的尺寸。';
  if (stack==='decode') return ({
    0:'撤销潜变量的标准化。', 1:'用卷积映射潜通道。', 2:'将潜变量卷积成特征。',
    21:'归一化解码特征。', 22:'逐元素激活解码特征。', 23:'把特征映为三色像素。', 24:'将像素裁入有效范围。',
  })[index];
  if (stack==='vae') return model==='wan'?({
    0:'把像素卷积成特征。', 15:'归一化编码特征。', 16:'逐元素激活编码特征。', 17:'生成后验分布参数。',
    18:'用卷积混合后验通道。',19:'从后验中取出均值。',20:'按通道标准化潜变量。',
  })[index]:({
    0:'把像素卷积成特征。',17:'归一化后激活特征。',18:'算出潜变量的分布参数。',19:'投影得到后验参数。',
  })[index];
}

// Only the compact diagram needs a second line. Keep verb compounds,
// tensor names and their indices intact at every intermediate scale.
const clauses = new Set((
  '读取描述场景 为两个分支 各行减去均值 按通道缩放 把输入行 按原坐标 让查询逐个 将分数除以 合并各头 '+
  '用门值控制 将新的视频行 用视频行 按权重加总 把各头读出 把文字更新 对写回后的行 把中间特征 将前馈增量 '+
  '让视频行 将两类视觉行 将图文条件 让输入依次 逐行做 用同一分母 将写回结果 按视觉索引 把两路声音'
).split(' '));
export function actionBreak(sentence) {
  const mid=Math.ceil(sentence.length/2);
  return [mid,mid-1,mid+1,mid-2,mid+2].find(i=>clauses.has(sentence.slice(0,i))) || mid;
}

export function actionText(model,n) {
  if (n.run && unitActions[n.run.stack]) return unitActions[n.run.stack];
  if (n.run || n.jump) {
    const step=n.run?.stack==='step' || n.jump?.unit==='step';
    return step?'用预测速度更新潜状态。':'让输入依次经过主干层。';
  }
  const id=n.math ? n.focus : n.id;
  if (n.math) {
    const combined={
      image:'接收画面与文字指令。', conditioning:'为首帧附上掩码。', refNoise:'编码参考帧并加噪。',
      condition:'从图文编码中取条件。', vrows:'分别准备音画目标行。', qrope:'按原位置旋转查询和键。',
      qnorm:model==='h3'?'各头独立归一化查询和键。':'拆头前归一化整行查询。',
      prob:model==='h3'?'用共同分母汇合各路值。':'用有效键的权重汇合值。',
      gate:'将门控增量加回原行。', crossk:'由文本构造键和值。', crossprob:'用视频查询读取文字。',
      down:'先扩展通道再映回原宽度。', decode0:'将潜视频重建为像素帧。',
      mono:'分声道重建两路波形。', unpack:'将视频行重建为像素帧。',
    };
    if(id==='q' && n.members.includes('k')) return '为各行生成查询和键。';
    if(combined[id]) return combined[id];
  }
  const sentence=n.unit ? stacked(n,model) : (model==='wan'?wan:h3)[id] || common[id];
  if(!sentence) throw Error('Missing action for '+model+'/'+id);
  return sentence;
}

// In the source view an instruction already has a precise verb phrase in
// most cases. Expand nominal captions here, retaining the original source
// label, result shape and line reference in the drawing's metadata.
const instructionVerbs = {
  'Q 线性投影':'将输入投影为查询', 'K 线性投影':'将输入投影为键', 'V 线性投影':'将输入投影为值',
  'Q 拆头':'将查询拆成多个头', 'K 拆头':'将键拆成多个头', 'V 拆头':'将值拆成多个头',
  '联合 QKV 投影':'一次投影生成 Q、K、V', '联合投影':'一次投影生成各分支', '视觉联合投影':'同时投影视觉行的 Q、K、V',
  '联合注意力分发':'调用音画联合注意力', '单头空间注意力':'用单头读取同帧各位置',
  '变长注意力':'按有效长度调用注意力', '变长视觉注意力':'逐段计算视觉注意力',
  '分组查询注意力':'让组内查询共用键和值', '非因果自注意力':'让各行双向读取',
  '输出投影':'把结果投回输出空间', '注意力输出投影':'将各头投回残差宽度',
  '值支路投影':'投影得到值分支', '门支路投影':'投影得到门分支',
  '门支路 GELU':'用 GELU 激活门分支', '门支路 SiLU':'用 SiLU 激活门分支',
  '联合读取':'让各路共享一组候选', '合并值和门的投影':'一次投影生成值和门',
  '值与门联合投影':'一次投影生成值和门', '门投影':'投影生成门值', '值投影':'投影生成值向量',
  '第一次残差相加':'加回第一条旁路', '第二次残差相加':'加回第二条旁路', '本轮残差相加':'加回本轮输入',
  '掩码在前':'把掩码拼在前面', '沿键位置做 softmax':'沿键轴归一化分数', '建立新残差':'把增量加回旧状态',
  '复数乘法':'将复数与相位因子相乘', '余弦表':'计算各位置的余弦', '正弦表':'计算各位置的正弦',
  '余弦项':'求相位的余弦项', '正弦项':'求相位的正弦项', '余弦与缩放':'计算并缩放余弦', '正弦与缩放':'计算并缩放正弦',
  '位置与频率外积':'对位置和频率做外积', '垂直与水平混合':'混合纵横两轴的分量',
  '四角行号':'找出四个角的行号', '双线性权重':'计算双线性插值权重', '四角求和':'将四个角的贡献相加',
  '纵向插值坐标':'求纵向插值坐标', '横向插值坐标':'求横向插值坐标', '图像预处理':'预处理输入图像',
  '噪声级之比':'求相邻噪声级的比值', '平移缩放因子':'将缩放因子加一',
  '稳定化与开方':'加 ε 后求平方根的倒数', '时间第一层':'通过首层时间映射', '时间第二层':'通过第二层时间映射',
  '时间投影':'投影时间嵌入', '文字升维':'把文字投到更宽的空间', 'GELU · tanh 近似':'用 tanh 近似 GELU',
  '单精度输入':'将输入转为单精度', '三维卷积嵌入':'用三维卷积映射图块', '后量化投影':'投影量化后的特征',
  '上采样滤波':'上采样后滤波', 'SnakeBeta':'用 SnakeBeta 激活波形特征', '时间交叠渐变':'在重叠段渐变混合',
  '层输入':'读取本层的输入行', '拆出 4 帧一组':'按每四帧分组', '长度前置零':'在长度向量前补零',
  '轴顺序':'按目标顺序重排各轴', '按通道门控':'逐通道乘上门值', '均方加 ε 再开方取倒数':'求均方加 ε 的平方根倒数',
};

export function instructionAction(tree,n) {
  if(n.origin) {
    const parent=tree.records.get(n.point?.id)||tree.records.get(n.origin);
    return actionText(tree.model,parent);
  }
  const label=n.label;
  const phrase=instructionVerbs[label];
  if(phrase) return phrase+'。';
  if (/^([QKV]) 半精度检查$/.test(label)) return '检查 '+label[0]+' 是否为半精度。';
  if (/^([QK]) 逐头 RMSNorm$/.test(label)) return '逐头归一化 '+label[0]+'。';
  if (/^(注意力|前馈|末端) · 转单精度$/.test(label)) return '将'+label.split(' ')[0]+'输入转为单精度。';
  if (/^(LayerNorm|RMSNorm)$/.test(label)) return '对各行做 '+label+'。';
  if (/(LayerNorm|RMSNorm)$/.test(label) && !label.startsWith('执行'))
    return label.replace(/\s*(LayerNorm|RMSNorm)$/,'做 $1')+'。';
  if (/^(GELU|SiLU) 激活$/.test(label)) return '用 '+label.split(' ')[0]+' 激活各元素。';
  if (/卷积$|插值$|注意力$|线性映射$/.test(label)) return '执行'+label+'。';
  if (/投影$/.test(label) && !/^(联合|逐行|合并)/.test(label)) return '执行'+label+'。';
  return label+'。';
}
