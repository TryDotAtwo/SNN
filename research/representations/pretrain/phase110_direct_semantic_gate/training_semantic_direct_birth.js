// Exact grouped Jensen lower for direct gate atop fixed relative arm.
// All supplied counts are directed conservative bounds; no raw accessed.
// This solver certifies conservative surrogate optimum over the declared
// monotone ULEB separate numerator/denominator codec plus OFF, not raw Q.
// Guard b>max(a_g), M>sum J. Fixed fee is exact incremental overhead.
// Every exact ULEB tier is dominated by its cumulative rectangle's
// nearest raw maximizers evaluated at actual shorter-or-equal wire.
// Named iteration cap and actual U64 default, no hard wall/RSS guarantee.
module.exports=(()=>{
const abs=x=>x<0n?-x:x, gcd=(a,b)=>{a=abs(a);b=abs(b);while(b){[a,b]=[b,a%b]}return a};
const Q=(n,d=1n)=>{n=BigInt(n);d=BigInt(d);if(!d)throw Error("zero denominator");if(d<0n){n=-n;d=-d};let g=gcd(n,d);return [n/g,d/g]};
const add=(x,y)=>Q(x[0]*y[1]+x[1]*y[0],x[1]*y[1]),neg=x=>[-x[0],x[1]],sub=(x,y)=>add(x,neg(y));
const mul=(x,y)=>Q(x[0]*y[0],x[1]*y[1]),div=(x,y)=>Q(x[0]*y[1],x[1]*y[0]),cmp=(x,y)=>x[0]*y[1]-y[0]*x[1],sum=a=>a.reduce(add,Q(0n)),min=(a,b)=>cmp(a,b)<0n?a:b,max=(a,b)=>cmp(a,b)>0n?a:b,half=x=>Q(x[0],2n*x[1]);
const num=x=>Number(x[0])/Number(x[1]),str=x=>x[0]+"/"+x[1],bl=x=>x===0n?0:abs(x).toString(2).length;
const decimal=s=>{s=String(s);let m=/^([+-]?)(\d+)(?:\.(\d*))?(?:[eE]([+-]?\d+))?$/.exec(s);if(!m)throw Error("decimal "+s);const p=m[3]||"",e=Number(m[4]||0)-p.length;let n=BigInt(m[2]+p)*(m[1]==="-"?-1n:1n);return e<0?Q(n,10n**BigInt(-e)):Q(n*10n**BigInt(e))};
const rfloat=(m,e)=>e>=0?Q(BigInt(m)<<BigInt(e)):Q(BigInt(m),1n<<BigInt(-e));
const ceil=(n,d)=>(n+d-1n)/d;
function log2q(x,bits=64){
 if(cmp(x,Q(1n))<0n)throw Error("log argument <1");let [n,d]=x,k=bl(n)-bl(d);if(n<d*(1n<<BigInt(k)))k--;d*=1n<<BigInt(k);const B=1n<<BigInt(bits);
 function ln1(a,b){ // a/b in [1,2], scaled positive bounds
 let l=B*(a-b)/(a+b),h=ceil(B*(a-b),a+b),pl=l,ph=h,sl=0n,sh=0n;
 const ll=l*l/B,hh=ceil(h*h,B);
 const steps=Math.ceil(bits/3)+2;
 for(let j=0;j<steps;j++){let c=BigInt(2*j+1);sl+=2n*pl/c;sh+=ceil(2n*ph,c);pl=pl*ll/B;ph=ceil(ph*hh,B);}
 return [sl,sh+3n*ph];
 }
 let [l,h]=ln1(n,d),[z,Z]=ln1(2n,1n);
 return [Q(BigInt(k)*B+B*l/Z,B),Q(BigInt(k)*B+ceil(B*h,z),B)];
}
function ul(n){if(n<0n)throw Error("negative ULEB");return Math.max(1,Math.ceil(bl(n)/7));}
function farey(x,N,D){ // greatest <= and least >= x under numerator/denominator caps, incl zero. Null upper if none.
 if(N<0n||D<1n)throw Error("bad cap");if(x[0]<0n)throw Error("negative x");
 let [p,q]=x;
 if(p<=N&&q<=D)return [x,x];
 if(p>N*q)return [Q(N),null];
 let a=0n,b=1n,c=1n,d=0n;
 for(let step=0;step<=2*(bl(p)+bl(q)+bl(N)+bl(D))+4;step++){
  if(a+c>N||b+d>D)return [Q(a,b),d?Q(c,d):null];
  let lo=p*b-q*a,hi=q*c-p*d;
  if(lo===0n)return [Q(a,b),Q(a,b)];
  if(hi===0n)return [Q(c,d),Q(c,d)];
  if(lo>=hi){
   let z=lo/hi;
   if(c)z=z<(N-a)/c?z:(N-a)/c;
   if(d)z=z<(D-b)/d?z:(D-b)/d;
   if(z===0n)return[Q(a,b),d?Q(c,d):null];
   [a,b]=[a+z*c,b+z*d];
  }else{
   let z=hi/lo;
   if(a)z=z<(N-c)/a?z:(N-c)/a;
   if(b)z=z<(D-d)/b?z:(D-d)/b;
   if(z===0n)return[Q(a,b),d?Q(c,d):null];
   [c,d]=[c+z*a,d+z*b];
  }
 }
 throw Error("farey step cap");
}
function make(beta,groups,M,E){
 const A=groups.filter(g=>g.J[0]>0n).map(g=>({j:g.J,a:mul(beta,min(g.upperP||Q(1n),div(g.JP,g.J)))}));
 if(!A.length||A.some(g=>g.a[0]<=0n)||M[0]<=0n||E[0]<=0n)throw Error("nonpositive aggregate");
 const b=div(M,E),J=sum(A.map(g=>g.j));
 if(cmp(J,M)>=0n||A.some(g=>cmp(g.a,b)>=0n))throw Error("monotone grouped surrogate unavailable");
 function h(x){ return sub(add(J,sum(A.map(g=>div(mul(g.j,sub(b,g.a)),add(x,g.a))))),M); }
 function value(x,bits){
 const z=A.map(g=>log2q(add(Q(1n),div(x,g.a)),bits));
 const [l,u]=log2q(add(Q(1n),div(x,b)),bits);
 return [sub(sum(z.map((z,i)=>mul(A[i].j,z[0]))),mul(M,u)),sub(sum(z.map((z,i)=>mul(A[i].j,z[1]))),mul(M,l))];
 }
 const U=div(sum(A.map(g=>mul(g.j,sub(b,g.a)))),sub(M,J));
 const bits=bl(M[0])+bl(M[1])+24;
 return {A,b,J,M,h,value,bits,U};
}
function solve(beta,groups,M,E,fixedBytes=7,cap=(1n<<64n)-1n){
 const P=make(beta,groups,M,E),{h,value,bits,U}=P;
 if(h(Q(0n))[0]<=0n)return{best:Q(0n),l:Q(0n),u:Q(0n),complete:true,reason:"no positive surrogate slope"};
 let l=Q(0n),r=U,eps=Q(1n,cap*cap+1n);
 let maxiter=4*(bl(cap)+bl(U[0])+bl(U[1])+1),iter=0;
 while(cmp(sub(r,l),eps)>=0n){
  if(iter++>maxiter)throw Error("root iteration cap");let t=half(add(l,r)),v=h(t);
  if(v[0]===0n){l=r=t;break;}if(v[0]>0n)l=t;else r=t;
 }
 // Global continuous bound: evaluate positive at r and negative at l.
 const upper=sub(sum(P.A.map(g=>mul(g.j,log2q(add(Q(1n),div(r,g.a)),bits)[1]))),mul(M,log2q(add(Q(1n),div(l,P.b)),bits)[0]));
 let caps=[];for(let k=1;k<=ul(cap);k++)caps.push(min(Q(cap),Q((1n<<BigInt(7*k))-1n))[0]);
 let rect=[];for(let i=0;i<caps.length;i++)for(let j=0;j<caps.length;j++)rect.push([i,j]);rect.sort((a,b)=>a[0]+a[1]-b[0]-b[1]);
 let best=Q(0n),L=Q(0n),H=Q(0n),seen=new Set(),pruned=0,tests=0;
 for(let [i,j] of rect){
  const fee=8*(fixedBytes+i+j+2);
  const Upaid=sub(upper,Q(fee));
  if(cmp(Upaid,L)<=0n){pruned++;continue;}
  // root bracket width <1/cap²: at most one admissible rate strictly inside. Neighbors of endpoints cover exact optimum.
  const offers=[...farey(l,caps[i],caps[j]),...farey(r,caps[i],caps[j])];
  // Exact value max only among nearest on each side, singleton OFF separate.
  for(let x of offers){
   if(!x||x[0]===0n||seen.has(str(x)))continue;seen.add(str(x));tests++;
   const feeReal=8*(fixedBytes+ul(x[0])+ul(x[1]));
   const [a,b]=value(x,bits),lo=sub(a,Q(feeReal)),hi=sub(b,Q(feeReal));
   if(cmp(lo,L)>0n){best=x;L=lo;}H=max(H,hi);
  }
 }
 return{best,l:L,u:max(L,H),complete:true,bracket:[l,r],continuousUpper:upper,rectangles:rect.length,pruned,tests,iterations:iter};
}
return {Q,add,sub,mul,div,cmp,sum,min,max,num,str,decimal,rfloat,ul,log2q,farey,solve,make};
})();
