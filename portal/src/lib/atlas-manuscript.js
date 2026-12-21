// Editorial typography for the early Wan notes that predate the Markdown
// math convention. Literals are matched before parsing, only in prose.
// Do not change source bytes, code examples, URLs or original line numbers.
const symbols = [
  ['d_K≈-sum_k (A_{K-1}...A_{k+1}) h_k e_k','d_K\\approx-\\sum_k(A_{K-1}\\cdots A_{k+1})\\,h_k e_k'],
  ['R_s = X_s W_x^T + M W_m^T + Z_I W_i^T + b','R_s=X_s W_x^\\top+M W_m^\\top+Z_I W_i^\\top+b'],
  ['q=norm_q(Q(x)), k=norm_k(K(context)), v=V(context)','q=N_Q(Q(x)),\\ k=N_K(K(C)),\\ v=V(C)'],
  ['sigma(u)=5u/(1+4u)','\\sigma(u)=\\frac{5u}{1+4u}'],
  ['v_cfg=v_neg+w(v_cond-v_neg)','v_{\\rm cfg}=v_{\\rm neg}+w(v_{\\rm cond}-v_{\\rm neg})'],
  ['v_cfg=v_null+w(v_cond-v_null)','v_{\\rm cfg}=v_{\\rm null}+w(v_{\\rm cond}-v_{\\rm null})'],
  ['x_sigma=(1-sigma)z+sigma eps','x_\\sigma=(1-\\sigma)z+\\sigma\\varepsilon'],
  ['v=eps-z','v=\\varepsilon-z'],
  ['v=v_null+w(v_cond-v_null)','v=v_{\\rm null}+w(v_{\\rm cond}-v_{\\rm null})'],
  ['x_{k+1}=x_k-h_k v_k','x_{k+1}=x_k-h_k v_k'],
  ['h_k=sigma_k-sigma_next','h_k=\\sigma_k-\\sigma_{\\rm next}'],
  ['d_k=x_k^S-x_k^D','d_k=x_k^S-x_k^D'],
  ['e_k=v_k^S(x_k^S)-v_k^D(x_k^S)','e_k=v_k^S(x_k^S)-v_k^D(x_k^S)'],
  ['P_k=d_k-h_k[v_k^D(x_k^S)-v_k^D(x_k^D)]','P_k=d_k-h_k[v_k^D(x_k^S)-v_k^D(x_k^D)]'],
  ['P_k=d_k-h_k[v_D(x_k^S)-v_D(x_k^D)]','P_k=d_k-h_k[v_D(x_k^S)-v_D(x_k^D)]'],
  ['N_k=-h_k[v_S(x_k^S)-v_D(x_k^S)]','N_k=-h_k[v_S(x_k^S)-v_D(x_k^S)]'],
  ['d_next=P+N','d_{\\rm next}=P+N'],
  ['N_k=-h_k e_k','N_k=-h_k e_k'],['d_{k+1}=P_k+N_k','d_{k+1}=P_k+N_k'],
  ['||P||²+||N||²+2<P,N>','\\lVert P\\rVert^2+\\lVert N\\rVert^2+2\\langle P,N\\rangle'],
  ['A_k=I-h_k J_x v_k^D','A_k=I-h_k J_x v_k^D'],['A_k=I-h_k J_xv_D','A_k=I-h_k J_x v_D'],
  ['v=F_{theta_e}(X_k,C,I,M,t_k,P)','v=F_{\\theta_e}(X_k,C,I,M,t_k,P)'],
  ['F(x,c)=A(x)+B(c)','F(x,c)=A(x)+B(c)'],['F(x,c)=A_c(x)','F(x,c)=A_c(x)'],
  ['Delta_x=F(x1,c0)-F(x0,c0)','\\Delta_x=F(x_1,c_0)-F(x_0,c_0)'],
  ['Delta_c=F(x0,c1)-F(x0,c0)','\\Delta_c=F(x_0,c_1)-F(x_0,c_0)'],
  ['Delta_xc=F(x1,c1)-F(x1,c0)-F(x0,c1)+F(x0,c0)','\\Delta_{xc}=F(x_1,c_1)-F(x_1,c_0)-F(x_0,c_1)+F(x_0,c_0)'],
  ['F11=F00+Delta_x+Delta_c+Delta_xc','F_{11}=F_{00}+\\Delta_x+\\Delta_c+\\Delta_{xc}'],
  ['delta_u=(1+s1)⊙delta_n+delta_s⊙n0+delta_b','\\Delta u=(1+s_1)\\odot\\Delta n+\\Delta s\\odot n_0+\\Delta b'],
  ['(1+s0)⊙delta_n+delta_s⊙n0+delta_b+delta_s⊙delta_n','(1+s_0)\\odot\\Delta n+\\Delta s\\odot n_0+\\Delta b+\\Delta s\\odot\\Delta n'],
  ['delta(g⊙y)=g1⊙delta_y+delta_g⊙y0','\\Delta(g\\odot y)=g_1\\odot\\Delta y+\\Delta g\\odot y_0'],
  ['xi_p=[x_p;z_I,p;m_p;1]∈R^130','\\xi_p=[x_p;z_{I,p};m_p;1]\\in\\mathbb R^{130}'],
  ['B=[W_x,W_I,W_M 1_16,b]∈R^(d×130)','B=[W_x,W_I,W_M\\mathbf 1_{16},b]\\in\\mathbb R^{d\\times130}'],
  ['r_p=B xi_p','r_p=B\\xi_p'],['r=B xi','r=B\\xi'],['r=Bxi','r=B\\xi'],
  ['H=I-11^T/d','H=I-\\mathbf 1\\mathbf 1^\\top/d'],
  ['G=B^T H B/d','G=B^\\top H B/d'],['G=B^THB/d','G=B^\\top H B/d'],
  ['s_p=sqrt(xi_p^T G xi_p+eps)','s_p=\\sqrt{\\xi_p^\\top G\\xi_p+\\varepsilon}'],
  ['LN(r_p)=H B xi_p/s_p','\\operatorname{LN}(r_p)=HB\\xi_p/s_p'],
  ['D_t=diag(1+s_sa(t)), b_t=b_sa(t)','D_t=\\operatorname{diag}(1+s_{\\rm sa}(t)),\\ b_t=b_{\\rm sa}(t)'],
  ['Wtilde_L=W_L D_t H B∈R^(d×130)','\\widetilde W_L=W_L D_t H B\\in\\mathbb R^{d\\times130}'],
  ['r1-r0=B1 delta_xi+(B1-B0)xi0','r_1-r_0=B_1\\Delta\\xi+(B_1-B_0)\\xi_0'],
  ['R_t=X_t W_x^T+S_I','R_t=X_tW_x^\\top+S_I'],
  ['delta_R=-h_k patch(v_k) W_x^T','\\Delta R=-h_k\\operatorname{patch}(v_k)W_x^\\top'],
  ['delta_R=delta_X W_x^T','\\Delta R=\\Delta X W_x^\\top'],
  ['delta_X=-h_k patch(v_k)','\\Delta X=-h_k\\operatorname{patch}(v_k)'],
  ['LN(r)=(HAx+Hc)/sqrt((||HAx||²+2<HAx,Hc>+||Hc||²)/d+eps)',
    '\\operatorname{LN}(r)=\\frac{HAx+Hc}{\\sqrt{(\\lVert HAx\\rVert^2+2\\langle HAx,Hc\\rangle+\\lVert Hc\\rVert^2)/d+\\varepsilon}}'],
  ['LN=HBxi/sqrt(xi^TGxi+eps)','\\operatorname{LN}=\\frac{HB\\xi}{\\sqrt{\\xi^\\top G\\xi+\\varepsilon}}'],
  ['u=(1+s)⊙n+b','u=(1+s)\\odot n+b'],
  ['Wtilde_L=W_L diag(1+s)HB','\\widetilde W_L=W_L\\operatorname{diag}(1+s)HB'],
  ['btilde_L=W_L b_shift+b_L','\\widetilde b_L=W_L b_{\\rm shift}+b_L'],
  ['l_p=Wtilde_L xi_p/sqrt(xi_p^TGxi_p+eps)+btilde_L','l_p=\\frac{\\widetilde W_L\\xi_p}{\\sqrt{\\xi_p^\\top G\\xi_p+\\varepsilon}}+\\widetilde b_L'],
  ['FFN=2Ndm','\\mathrm{FFN}=2Ndm'],['SA=4Nd²+2N²d','\\mathrm{SA}=4Nd^2+2N^2d'],
  ['CA=2Nd²+2Ld²+2NLd','\\mathrm{CA}=2Nd^2+2Ld^2+2NLd'],
  ['R_k=X_k W_x^T+M W_m^T+Z_I W_I^T+1 b^T','R_k=X_kW_x^\\top+MW_m^\\top+Z_IW_I^\\top+\\mathbf 1 b^\\top'],
  ['S_I=M W_m^T+Z_I W_I^T+1 b^T','S_I=MW_m^\\top+Z_IW_I^\\top+\\mathbf 1 b^\\top'],
  ['M=m 1_16^T','M=m\\mathbf1_{16}^\\top'],['m_p=1[tau(p)=0]','m_p=\\mathbf 1[\\tau(p)=0]'],
  ['M W_m^T=m( W_m 1_16)^T','MW_m^\\top=m(W_m\\mathbf1_{16})^\\top'],
  ["K_{e,ell}=norm_k(C' W_K^T+b_K)","K_{e,\\ell}=\\operatorname{norm}_k(C'W_K^\\top+b_K)"],
  ["V_{e,ell}=C' W_V^T+b_V","V_{e,\\ell}=C'W_V^\\top+b_V"],
  ['a=softmax(Kq/sqrt(dh))','a=\\operatorname{softmax}(Kq/\\sqrt{d_h})'],
  ['A(q)=V^T a','A(q)=V^\\top a'],
  ['J_A=V^T(diag(a)-aa^T)K/sqrt(dh)','J_A=V^\\top(\\operatorname{diag}(a)-aa^\\top)K/\\sqrt{d_h}'],
  ["q'=q+delta_q","q'=q+\\Delta q"],
  ["a'_i=a_i exp((K delta_q)_i/sqrt(dh))/sum_j a_j exp((K delta_q)_j/sqrt(dh))",
    "a'_i=\\frac{a_i\\exp((K\\Delta q)_i/\\sqrt{d_h})}{\\sum_j a_j\\exp((K\\Delta q)_j/\\sqrt{d_h})}"],
  ['u_k=(1+s_k)⊙LN(r_k)+b_k','u_k=(1+s_k)\\odot\\operatorname{LN}(r_k)+b_k'],
  ['delta_u=(1+s_{k+1})⊙delta_n+delta_s⊙n_k+delta_b','\\Delta u=(1+s_{k+1})\\odot\\Delta n+\\Delta s\\odot n_k+\\Delta b'],
  ['SA=40*(4Nd²+2N²d)','\\mathrm{SA}=40(4Nd^2+2N^2d)'],
  ['CA=40*(2Nd²+2Ld²+2NLd)','\\mathrm{CA}=40(2Nd^2+2Ld^2+2NLd)'],
  ['FFN=40*2Ndm','\\mathrm{FFN}=40\\cdot2Ndm'],
  ['C(rho)/C(1)=0.5153728251*rho²+0.4832800118*rho+0.0013471631',
    '\\frac{C(\\rho)}{C(1)}=0.5153728251\\rho^2+0.4832800118\\rho+0.0013471631'],
];

const legacy = {
  '03_INFORMATION_DEPENDENCY':{
    66:'n_1=\\operatorname{LN}_1(r),\\quad u_1=(1+s_{\\rm sa}(t))\\odot n_1+b_{\\rm sa}(t)',
    67:'y_{\\rm sa}=\\operatorname{SA}(u_1;P),\\quad r_1=r+g_{\\rm sa}(t)\\odot y_{\\rm sa}',
    68:'\\begin{aligned} n_3&=\\operatorname{LN}_3(r_1),\\\\ y_{\\rm ca}&=\\operatorname{CA}(n_3; K(C),V(C)),\\\\r_2&=r_1+y_{\\rm ca}\\end{aligned}',
    69:'n_2=\\operatorname{LN}_2(r_2),\\quad u_2=(1+s_{\\rm ffn}(t))\\odot n_2+b_{\\rm ffn}(t)',
    70:'\\begin{aligned}y_{\\rm ffn}&=W_2\\operatorname{GELU}(W_1u_2+b_1)+b_2,\\\\r_3&=r_2+g_{\\rm ffn}(t)\\odot y_{\\rm ffn}\\end{aligned}',
    83:'l_p=W_L[D_t H B\\xi_p/s_p+b_t]+b_L',
    84:'\\phantom{l_p}=(W_LD_t H B)\\xi_p/s_p+(W_L b_t+b_L).',
  },
  'MECHANISM_REVIEW':{
    37:'n_1=\\operatorname{LN}_1(r),\\quad u_1=(1+s_{\\rm sa})\\odot n_1+b_{\\rm sa}',
    38:'r_1=r+g_{\\rm sa}\\odot\\operatorname{SA}(u_1;P)',
    39:'r_2=r_1+\\operatorname{CA}(\\operatorname{LN}_3(r_1),K(C),V(C))',
    40:'n_2=\\operatorname{LN}_2(r_2),\\quad u_2=(1+s_{\\rm ffn})\\odot n_2+b_{\\rm ffn}',
    41:'r_3=r_2+g_{\\rm ffn}\\odot\\operatorname{FFN}(u_2).',
  },
};

export function earlyNotation(id,text) {
  if(!/^(01_|02_|03_|MECHANISM_REVIEW|RESEARCH_)/.test(id)) return text;
  let code=false, display=false;
  return text.split('\n').map((line,i)=>{
    if (line.startsWith('\x60\x60\x60')) code=!code;
    if (line.trim()==='$$') display=!display;
    if (code || display || !line.includes('=')) return line;
    if (legacy[id]?.[i+1]) return '$'+legacy[id][i+1]+'$';
    return line.split(/(\x60[^\x60]*\x60|\$[^$]*\$|https?:\/\/[^\s)]+)/).map((chunk,j)=>{
      if(j%2) return chunk;
      for (const [plain,tex] of symbols) chunk=chunk.replaceAll(plain,()=>'$'+tex+'$');
      return chunk;
    }).join('');
  }).join('\n');
}

export function distinctLines(id) { return legacy[id] || {}; }
