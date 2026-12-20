// Two clean states z=+1 and -1 mixed with independent N(0,1) noise.
// u=1-sigma runs from noise to data. This is a teaching distribution, not Wan.
export function posterior(prior, u, x) {
  if (!(prior>0 && prior<1 && u>=0 && u<1 && Number.isFinite(x)))
    throw new RangeError('无效的条件或进度');
  const logOdds=Math.log(prior/(1-prior))+2*u*x/(1-u)**2;
  const upper=1/(1+Math.exp(-logOdds));
  const endpoint=2*upper-1;
  return {upper, endpoint, velocity:(endpoint-x)/(1-u)};
}

export const priors = [0.5,0.3,0.7];
export function flowPath(prior, noise=0.22) {
  // With a discrete data law the field becomes singular at u=1.
  // Integrate to .99 and leave the terminal guide separate from the samples.
  const speed=(u,x)=>posterior(prior,u,x).velocity;
  const step=1/400;
  const samples=[];
  let x=noise;
  for(let i=0;i<=396;i++){
    const u=i*step;
    if(i%4===0)samples.push({u,x,...posterior(prior,u,x)});
    if(i===396)break;
    const a=speed(u,x);
    const b=speed(u+step/2,x+step*a/2);
    const c=speed(u+step/2,x+step*b/2);
    const d=speed(u+step,x+step*c);
    x+=step*(a+2*b+2*c+d)/6;
  }
  return samples;
}
