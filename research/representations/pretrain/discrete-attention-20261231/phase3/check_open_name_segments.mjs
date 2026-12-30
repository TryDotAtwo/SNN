function verify(){
 const gcd=(a,b)=>{while(b){let c=a%b;a=b;b=c}return a<0n?-a:a}, R=(a,b=1n)=>{a=BigInt(a);b=BigInt(b);const g=gcd(a,b);return[a/g,b/g]},add=(x,y)=>R(x[0]*y[1]+y[0]*x[1],x[1]*y[1]),mul=(x,y)=>R(x[0]*y[0],x[1]*y[1]),sub=(x,y)=>R(x[0]*y[1]-y[0]*x[1],x[1]*y[1]),eq=(x,y)=>x[0]===y[0]&&x[1]===y[1],zero=R(0),one=R(1);
 function words(L){let out=[];for(let n=1;n<=L;n++)for(let k=0;k<2**n;k++)out.push(k.toString(2).padStart(n,'0'));return out}
 let pairs=0, cases=0, masschecks=0, exhaustion=0;
 for(let L=1;L<=3;L++){
  let universe=words(L),B=universe.map((s,i)=>1n+BigInt((i*7+s.length)%11)),BT=B.reduce((a,b)=>a+b);
  function law(h){
   const n=new Map;
   for(let i=0;i<h.length;i++)for(let k=1;k<=L&&i+k<=h.length;k++){let s=h.slice(i,i+k);n.set(s,(n.get(s)||0)+1)}
   let X=universe.map((s,i)=>({s,b:R(B[i],BT),old:n.has(s),w:BigInt((n.get(s)||0)+1)})),W=X.filter(x=>x.old).reduce((a,x)=>a+x.w,0n),Z=X.filter(x=>!x.old).reduce((a,x)=>add(a,x.b),zero);
   let fresh=Z[0]!==0n?BigInt(1+h.length%4):0n;if(!fresh)exhaustion++;
   let den=W+fresh;
   let items=X.map(x=>({ ...x,p:x.old?R(x.w,den):mul(R(fresh,den),R(x.b[0]*Z[1],x.b[1]*Z[0]))}));
   // never divide by zero: when Z=0 no non-old elements exist.
   function prefix(v){
    let old=zero,bb=zero,bbOld=zero;
    for(const x of items)if(x.s.startsWith(v)){bb=add(bb,x.b);if(x.old){old=add(old,x.p);bbOld=add(bbOld,x.b)}}
    let m=old;if(fresh){let a=sub(bb,bbOld);m=add(m,mul(R(fresh,den),R(a[0]*Z[1],a[1]*Z[0])))}
    let direct=items.filter(x=>x.s.startsWith(v)).reduce((y,x)=>add(y,x.p),zero);
    if(!eq(m,direct))throw Error('prefix law mismatch');masschecks++;return m;
   }
   return {items,prefix}
  }
  function prefixDP(w){ if(!w.length)return one;let F=Array(w.length+1).fill(zero);F[0]=one;
   let all=zero;
   for(let s=0;s<w.length;s++){if(!F[s][0])continue;let q=law(w.slice(0,s));
    all=add(all,mul(F[s],q.prefix(w.slice(s))));
    for(let x of q.items)if(w.startsWith(x.s,s)&&s+x.s.length<w.length) F[s+x.s.length]=add(F[s+x.s.length],mul(F[s],x.p));
   }
   return all
  }
  // Literal recursion over segment draws, no boundary DP or prefix closed form.
  function literal(w,s=0){if(s===w.length)return one;let tot=zero;for(const x of law(w.slice(0,s)).items){let rem=w.slice(s);
    if(x.s.startsWith(rem))tot=add(tot,x.p);else if(rem.startsWith(x.s))tot=add(tot,mul(x.p,literal(w,s+x.s.length)));
  }return tot}
  for(let n=0;n<=8;n++)for(let k=0;k<2**n;k++){let w=n?k.toString(2).padStart(n,'0'):'';let u=prefixDP(w),v=literal(w);if(!eq(u,v))throw Error('prefix DP mismatch '+w);cases++;
    let sum=add(prefixDP(w+'0'),prefixDP(w+'1'));if(!eq(sum,u))throw Error('not normalized '+w);pairs++;
  }
 }
 return {cases,normalizationChecks:pairs,prefixMassChecks:masschecks,exhaustedDictionaryCalls:exhaustion};
}
console.log(JSON.stringify(verify()));