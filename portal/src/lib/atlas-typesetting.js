// Break only the long displays reviewed in the pinned snapshot. Retain the
// original source in the KaTeX annotation for copying and source comparison.
const paired = new Set([
  '05F:157','05G:91','05G:235','05G:307','05G:353','05C:25','05C:41','05C:113',
  '05E:32','05D:70','05D:104','08D:49','11:32','11:39','11:51','11:94',
  '08A:137','08A:152','07B:53','07B:65','09:477','04:27','04:81','05:27',
  '08B:13','08B:89','08B:96',
]);
const cut = {
  '05F:45':['+16('],
  '05F:226':[String.raw`\left(\sum_{h'}`],
  '05F:257':['\\prod_'],
  '05G:315':['-L(0,','=2+0'],
  '05E:272':['+O(Nr_k'],
  '05D:233':['+\\lambda_{\\rm resp}','+\\lambda_{\\rm cost}'],
  '08A:137':['+\\sum_{j'],
  '09A:84':['+SMHM'],
  '10A:44':['+\\frac1{2r}'],
  '10A:105':['=\\frac{Z_'],
  '11:51':['=\\frac{Z^'],
  '11:94':['\\sqcup\\mathcal I_{V}'],
  '08B:42':['=838'],
  '08B:191':['+T_{\\rm blocks}','+T_{\\rm decode}'],
};

export function displayTex(id,line,source) {
  const key=id.split('_')[0]+':'+line;
  if (key==='07A:168') {
    // Name the time-modulated rows locally to fit both operations side
    // by side with the graph. Substitute them back for the original TeX.
    const term=String.raw`(1+s_{\mathrm{head}})\odot\operatorname{LN}(R_k^{(40)})`+
      '\n'+String.raw`+b_{\mathrm{head}}`;
    if (!source.includes(term)) throw Error('Review output head formula');
    const rows='\\widetilde R_k';
    return '\\begin{gathered}'+rows+'='+term+',\\\\[.48em]'+source.replace(term,rows)+'\\end{gathered}';
  }
  if (key==='08B:42') {
    // The two unit labels in the original file contain a newline followed
    // by "m" where the TeX roman-face command was split. No quantity changes.
    source=source.replace(/\{\nm (bytes|GiB)\}/g,'\\mathrm{$1}');
  }
  if(!paired.has(key) && !cut[key]) return source;
  let text=source;
  if(paired.has(key)) {
    text=text.replace(/,\s*\\q(?:q)?uad\s*/g,',\u0000');
  }
  for(const token of cut[key] || []) {
    if(!text.includes(token)) throw Error('Review formula line wrap '+id+' '+line);
    text=text.replace(token,'\u0000'+(/^[+-]/.test(token)?'{}':'')+token);
  }
  const lines=text.split('\u0000');
  return '\\begin{gathered}'+lines.join('\\\\[.48em]')+'\\end{gathered}';
}
