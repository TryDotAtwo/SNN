function verify(){
 let maxcutAssignments=0,graphs=0;let ratio=(m)=>{const a=BigInt(m);return[3n**a,2n**a]};
 for(let n=2;n<=5;n++){let es=[];for(let i=0;i<n;i++)for(let j=i+1;j<n;j++)es.push([i,j]);
 for(let G=0;G<2**es.length;G++){graphs++;for(let mask=0;mask<2**n;mask++){let cut=0,num=1n,den=1n;
  for(let i=0;i<es.length;i++)if(G>>i&1){let [u,v]=es[i],x=mask>>u&1,y=mask>>v&1;cut+=(x!==y);
   for(let b of [0,1]){let hit=Number(x===b)+Number(y===1-b);let r=3n**BigInt(hit);if(r>4n){num*=r;den*=4n;}}
  }let [a,b]=ratio(2*cut);if(num*b!==den*a)throw Error('reduction');maxcutAssignments++;}}}
 let seed=239815;const rnd=n=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return Math.floor(seed*n/2**32)};let signChecks=0,mincutChecks=0,frustrated=0;
 function sign(V){return Math.sign(V[0]+V[3]-V[1]-V[2])}
 function flow(n,edges,u,C){let S=n,T=n+1,N=n+2,A=Array.from({length:N},()=>Array(N).fill(0));for(let [i,j,w]of edges){A[i][j]+=w;A[j][i]+=w}
  for(let i=0;i<n;i++){if(u[i]>=0)A[S][i]+=u[i];else{C+=u[i];A[i][T]+=-u[i]}}
  let z=0;while(true){let p=Array(N).fill(-1),Q=[S];p[S]=S;for(let k=0;k<Q.length;k++){let i=Q[k];for(let j=0;j<N;j++)if(p[j]===-1&&A[i][j]>0){p[j]=i;Q.push(j)}}if(p[T]===-1)break;let d=Infinity;for(let j=T;j!==S;j=p[j])d=Math.min(d,A[p[j]][j]);for(let j=T;j!==S;j=p[j]){A[p[j]][j]-=d;A[j][p[j]]+=d}z+=d}return C+z}
 for(let t=0;t<1000;t++){let n=2+rnd(7);let es=[];let u0=Array.from({length:n},()=>rnd(15)-7);
  for(let i=0;i<n;i++)for(let j=i+1;j<n;j++)if(rnd(3)===0)es.push([i,j,Array.from({length:4},()=>rnd(19)-9)]);
  let exists=false,best=-Infinity;for(let m=0;m<2**n;m++){let good=true,gain=0;for(let i=0;i<n;i++)gain+=u0[i]*(m>>i&1);for(let [i,j,V]of es){let x=m>>i&1,y=m>>j&1;gain+=V[2*x+y];let s=sign(V);if(s&&Number(x!==y)!==Number(s<0))good=false;}if(good)exists=true;best=Math.max(best,gain)}
  let G=Array.from({length:n},()=>[]);for(let [i,j,V]of es){let s=sign(V);if(s){let a=Number(s<0);G[i].push([j,a]);G[j].push([i,a]);}}
  let g=Array(n).fill(-1),ok=true;for(let i=0;i<n;i++)if(g[i]<0){g[i]=0;let Q=[i];for(let k=0;k<Q.length;k++){let a=Q[k];for(let[b,p]of G[a]){let z=g[a]^p;if(g[b]<0){g[b]=z;Q.push(b)}else if(g[b]!==z)ok=false}}}
  if(ok!==exists)throw Error('signed parity');signChecks++;if(!ok){frustrated++;continue}
  let C=0,U=Array(n).fill(0),W=[];for(let i=0;i<n;i++){let a=-2*u0[i]*g[i],b=-2*u0[i]*(1^g[i]);C+=a;U[i]+=b-a}
  for(let [i,j,V]of es){let E=(x,y)=>-2*V[2*(x^g[i])+(y^g[j])],c=E(0,0),w=(E(1,0)+E(0,1)-E(0,0)-E(1,1))/2;if(w<0)throw Error('not submodular');C+=c;U[i]+=E(1,0)-c-w;U[j]+=E(0,1)-c-w;W.push([i,j,w]);}
  if(flow(n,W,U,C)!==-2*best)throw Error('min-cut');mincutChecks++;
 }
 return {graphs,maxcutAssignments,signChecks,mincutChecks,frustrated};
}
console.log(JSON.stringify(verify()));