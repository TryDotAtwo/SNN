// Exact mixed-loss correction of a single write-route substitution.
const op=(a,s)=>[s,1-s,0,1][a];
function trainLoss(xs,route,ops,init,loss,change=-1,dest=-1){
 const h=init.slice();let result=0;
 for(let t=0;t<xs.length;t++){
  result+=loss(t,h);
  let z=xs[t]===change?dest:route[xs[t]];
  h[z]=op(ops[t],h[z]);
 }return result;
}
function exact(xs,route,ops,init,loss,B){
 const T=xs.length,A=route.length,base=[init.slice()];
 for(let t=0;t<T;t++){
  const h=base[t].slice(),z=route[xs[t]];h[z]=op(ops[t],h[z]);base.push(h);
 }
 const occ=Array.from({length:A},()=>[]);
 for(let t=0;t<T;t++)occ[xs[t]].push(t);
 const suffix=[], par=[], reset=[], rstVal=[], nextReset=[], single=[];
 // Dense time arrays in this control; sparse real implementation can use event lists.
 for(let z=0;z<B;z++){
  let q=[0], r=[-1], v=[0], V=Array.from({length:T+1},()=>[0,0]),
      nr=Array(T+1).fill(T);
  for(let t=0;t<T;t++){
   const a=route[xs[t]]===z?ops[t]:0;
   q.push(q[t]^(a===1?1:0));r.push(a>=2?t:r[t]);v.push(a>=2?a-2:v[t]);
  }
  for(let t=T-1;t>=0;t--){
   const a=route[xs[t]]===z?ops[t]:0;
   nr[t]=a>=2?t:nr[t+1];
   for(let s=0;s<2;s++){let h=base[t].slice();h[z]=s;
      V[t][s]=loss(t,h)-loss(t,base[t])+V[t+1][op(a,s)];}
  }
  suffix.push(V);par.push(q);reset.push(r);rstVal.push(v);nextReset.push(nr);
 }
 const interval=(z,s,l,r)=>reset[z][r]>=l?rstVal[z][r]^par[z][r]^par[z][reset[z][r]+1]:s^par[z][r]^par[z][l];
 const pref=Array.from({length:B},()=>Array(B));
 for(let b=0;b<B;b++)for(let z=b+1;z<B;z++){
  const p=[0];for(let t=0;t<T;t++){
   let h=base[t],h1=h.slice(),h2=h.slice(),h12=h.slice();
   h1[b]^=1;h2[z]^=1;h12[b]^=1;h12[z]^=1;
   p.push(p[t]+loss(t,h12)-loss(t,h1)-loss(t,h2)+loss(t,h));
  }
  pref[b][z]=pref[z][b]=p;
 }
 for(let x=0;x<A;x++)for(let z=0;z<B;z++){
  const b=route[x];if(z===b)continue;
  let sb=init[b],sz=init[z],last=0,db=0,dz=0,interaction=0;
  for(let i=0;i<occ[x].length;i++){
   const t=occ[x][i], next=i+1<occ[x].length?occ[x][i+1]:T-1;
   sb=interval(b,sb,last,t);sz=interval(z,sz,last,t);
   const nb=sb,nz=op(ops[t],sz);
   db+=suffix[b][t+1][nb]-suffix[b][t+1][op(ops[t],sb)];
   dz+=suffix[z][t+1][nz]-suffix[z][t+1][sz];
   sb=nb;sz=nz;last=t+1;
   if(t+1<T&&sb!==base[t+1][b]&&sz!==base[t+1][z]){
     const u=Math.min(next,nextReset[b][t+1],nextReset[z][t+1],T-1);
     if(u>=t+1)interaction+=pref[b][z][u+1]-pref[b][z][t+1];
   }
  }
  const actual=trainLoss(xs,route,ops,init,loss,x,z)-trainLoss(xs,route,ops,init,loss);
  if(db+dz+interaction!==actual)throw Error(JSON.stringify({xs,route,ops,init,x,z,db,dz,interaction,actual}));
 }
 return A*(B-1);
}
let replacements=0;
for(let w=0;w<3**6;w++){
 const xs=Array.from({length:6},(_,i)=>Math.floor(w/3**i)%3);
 for(let mode=0;mode<24;mode++){
  const route=[mode%3,(mode>>1)%3,(mode>>2)%3];
  const ops=xs.map((x,t)=>(x+t+mode)%4);
  const init=Array.from({length:3},(_,i)=>(mode>>i)&1);
  // Includes nonlinear interactions of all three bits and time-dependent losses.
  const loss=(t,h)=> (h[0]^(h[1]&h[2]))*((t+mode)%7+1)+h[0]*h[1]*3-h[2]*2;
  replacements+=exact(xs,route,ops,init,loss,3);
 }
}
console.log(JSON.stringify({replacements,mismatches:0}));
