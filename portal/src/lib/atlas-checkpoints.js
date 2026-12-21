// Display variants of the same relationships as the operation inspector.
// Pre-render the handful of symbolic expressions, leaving dimensions, layer
// numbers and measured quantities tied to the current execution.
const formulas={
  scores: 'S=QK^{\\mathsf T}', scaled:'L=S/\\sqrt{128}',
  context:'o_i=\\sum_j p_{ij}v_j',
  conditioned:'u=(1+s_{\\rm sa})\\odot\\operatorname{LN}(r)+b_{\\rm sa}',
  nextV:'x_{k+1}=x_k-(\\sigma_k-\\sigma_{k+1})v_k',
  cross:'r_c=r_a+\\operatorname{CA}(\\operatorname{LN}_3(r_a),C)',
  attention:'a_i=\\sum_j\\operatorname{softmax}(L_i)_j\\,v_j',
  prob:'p_{ij}=\\frac{\\exp L_{ij}}{\\sum_{k\\in\\mathcal V}\\exp L_{ik}}',
  afterSelf:'r_a=r+g_{\\rm sa}\\odot(W_O a+b_O)',
  afterFFN:'r_{\\ell+1}=r_c+g_{\\rm ff}\\odot f',
  write:'\\begin{aligned}u&=(1+s_{\\rm ff})\\odot\\operatorname{LN}(r_c)+b_{\\rm ff}\\\\ f&=W_2\\operatorname{GELU}(W_1u+b_1)+b_2\\end{aligned}',
  qheads:'Q=\\operatorname{reshape}(\\operatorname{RMSNorm}(uW_Q+b_Q))',
  kheads:'K=\\operatorname{reshape}(\\operatorname{RMSNorm}(uW_K+b_K))',
  vheads:'V=\\operatorname{reshape}(uW_V+b_V)',
  joint:'o_i=\\frac{U_C+U_R+U_V+U_A}{Z_C+Z_R+Z_V+Z_A}',
  modulation:'u_i=(1+s_{t_i,m_i})\\odot\\operatorname{RMSNorm}(r_i)+b_{t_i,m_i}',
  jointAfter:'r_a=r+g_{\\rm attn}\\odot W_O(o)',
  swiglu:'f=W_{\\rm down}(v\\odot\\operatorname{SiLU}(g))',
  jointFFN:'r_{\\ell+1}=r_a+g_{\\rm ff}\\odot f',
  advance:'x_{k+1}^{m}=x_k^m+\\Delta t_k^m\\,v_k^m',
};

export function typesetCheckpoints(katex) {
  return Object.fromEntries(Object.entries(formulas).map(([k,tex])=>
    [k,katex.renderToString(tex,{displayMode:true,trust:false,strict:'error'})]));
}

export function describeMath(el, model, n, equations) {
  if(!el || !n) return;
  const h3=model==='h3';
  const shared={crossscores:'scores',crossscaled:'scaled',crossprob:'prob',crosscontext:'context'};
  const specialized=h3?{
    conditioned:'modulation', attention:'joint', prob:'joint', afterSelf:'jointAfter',
    write:'swiglu', up:'swiglu', act:'swiglu', afterFFN:'jointFFN', nextV:'advance', nextA:'advance',
    qheads:null,kheads:null,vheads:null,
  }:{up:'write',afterCross:'cross'};
  const key=Object.hasOwn(specialized,n.id)?specialized[n.id]:shared[n.id] || n.id;
  if(!key || !Object.hasOwn(equations,key)) return;
  const display=document.createElement('span');
  display.className='ar-op-equation';
  display.innerHTML=equations[key];
  let note=n.detail;
  if (['afterCross','nextA','nextV','scores','crossscores'].includes(n.id)) note=note.split('。').slice(1).join('。');
  else if (key==='joint') note='图文、参考帧、目标视频与音频分别贡献分子和分母。分块计算时要先对齐指数的尺度，再合并各组的分子与分母。';
  else if (key==='swiglu') note='同一投影产生值分支 v 与门分支 g。门激活后逐元素相乘，再投回主干宽度。';
  else if (key==='prob') note='每个查询仅在可见键集合 𝒱 内分配权重，总和为 1。';
  else if(!['context','scaled'].includes(key)) note='';
  el.replaceChildren(display,document.createTextNode(note));
}
