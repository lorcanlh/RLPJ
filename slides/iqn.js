// Offline inference for the exported MLP IQN. The 40 observations are from
// the alpha=1 trajectory, before each decision. No score table is read.
(function(){
  'use strict';
  const {weights,obs}=window.IQN_DEMO;
  const w={};
  for(const [name,data] of Object.entries(weights)){
    const bytes=Uint8Array.from(atob(data), c=>c.charCodeAt(0));
    w[name]=new Float32Array(bytes.buffer);
  }
  function dense(x,name,relu=true){
    const matrix=w[name+'.weight'],bias=w[name+'.bias'];
    const out=new Float32Array(bias.length);
    let k=0;
    for(let i=0;i<bias.length;i++){
      let value=bias[i];
      for(let j=0;j<x.length;j++)value+=x[j]*matrix[k++];
      out[i]=relu?Math.max(0,value):value;
    }
    return out;
  }
  const vectors=obs.map(x=>dense(dense(x,'encoder.net.1'),'encoder.net.3'));
  function scores(step,alpha){
    if(!Number.isInteger(step)||step<1||step>vectors.length||!(alpha>=0.1&&alpha<=1))throw RangeError('Invalid step or alpha');
    const psi=vectors[step-1],grid=w.cos_grid;
    const q=new Float64Array(5),cos=new Float32Array(grid.length);
    for(let n=0;n<32;n++){
      const tau=Math.fround((n+0.5)/32*Math.fround(alpha));
      for(let k=0;k<cos.length;k++)cos[k]=Math.cos(Math.fround(grid[k]*tau));
      const phi=dense(cos,'cos_embedding.0');
      for(let j=0;j<phi.length;j++)phi[j]*=psi[j];
      const z=dense(dense(phi,'quantile_head.0'),'quantile_head.2',false);
      for(let a=0;a<5;a++)q[a]+=z[a]/32;
    }
    return Array.from(q);
  }
  window.iqnScores=scores;
})();
