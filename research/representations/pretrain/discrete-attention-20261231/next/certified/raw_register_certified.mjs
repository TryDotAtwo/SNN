import fs from "node:fs";
import {pathToFileURL} from "node:url";

"use strict";
// Independent raw-register-v1 likelihood verifier. No trainer/posterior reuse.
function check(b,m="assertion"){if(!b)throw Error(m);}
const gcd=(a,b)=>{while(b){[a,b]=[b,a%b];}return a;};
const R=(n,d=1n)=>{n=BigInt(n);d=BigInt(d);check(n>=0n&&d>0n);if(n===0n)return [0n,1n];const g=gcd(n,d);return [n/g,d/g];};
const Z=R(0),O=R(1);
const ra=(x,y)=>R(x[0]*y[1]+y[0]*x[1],x[1]*y[1]);
const rm=(x,y)=>R(x[0]*y[0],x[1]*y[1]);
const rd=(x,y)=>R(x[0]*y[1],x[1]*y[0]);
const rc=(x,y)=>x[0]*y[1]>y[0]*x[1]?1:(x[0]*y[1]===y[0]*x[1]?0:-1);
const rl=x=>x[0]===0n?-Infinity:logBig(x[0])-logBig(x[1]);
const bitlen=x=>x===0n?0:x.toString(2).length;
function logBig(x){const b=bitlen(x),shift=Math.max(0,b-52);return Math.log(Number(x>>BigInt(shift)))+shift*Math.LN2;}
function docBytes(doc){
  if(typeof doc==="string"){check([...doc].every(c=>c.charCodeAt(0)<=127),"fixture string is ASCII only");return [...doc].map(c=>c.charCodeAt(0));}
  const a=Array.from(doc);check(a.every(x=>Number.isInteger(x)&&x>=0&&x<256));return a;
}
function context(d,t,k){return d.slice(t-k,t).map(x=>x.toString(16).padStart(2,"0")).join("");}
function safeInt(x){if(typeof x==="number")check(Number.isSafeInteger(x));return BigInt(x);}
function prep(model,rawDoc){
  check(model.format==="raw-register-v1");
  const doc=docBytes(rawDoc),den=safeInt(model.denominator),order=model.order;
  check(den>=2n&&Number.isInteger(order)&&order>=0);
  const rows=new Map(Object.entries(model.base).map(([ctx,row])=>{
    const items=Object.entries(row).map(([x,n])=>[Number(x),safeInt(n)]);
    check(items.every(([x,n])=>Number.isInteger(x)&&0<=x&&x<256&&n>0n));
    return [ctx,{N:items.reduce((a,b)=>a+b[1],0n),D:BigInt(items.length),m:new Map(items)}];
  }));
  const root=rows.get("")||{N:0n,D:0n,m:new Map()};
  function leaf(tree,features){
    let p=0;
    for(let i=0;i<tree.length;i++){
      const n=tree[p];check(n,"tree node absent");
      if("k" in n)return safeInt(n.k);
      check(Number.isInteger(n.f)&&0<=n.f&&n.f<features.length);
      p=n.yes.includes(features[n.f])?n.one:n.zero;
    }throw Error("tree cycle");
  }
  let tape=[],pp=256,p=256;
  for(let t=0;t<doc.length;t++){
    const x=doc[t];
    let b=R(2n*(root.m.get(x)||0n)+1n,2n*root.N+256n);
    for(let k=1;k<=Math.min(order,t);k++){let row=rows.get(context(doc,t,k));
      if(row)b=rd(ra(R(row.m.get(x)||0n),rm(R(row.D),b)),R(row.N+row.D));
    }
    const en=leaf(model.emit,[p,pp]),wn=leaf(model.write,[x,p]);
    check(0n<=en&&en<den&&0n<=wn&&wn<=den,"invalid gate");
    tape.push({x,b,e:R(en,den),ne:R(den-en,den),w:R(wn,den),nw:R(den-wn,den),zero:wn===den});
    pp=p;p=x;
  }
  return tape;
}
// Direct exact sum-product over explicit active register states, independent from lazy recurrence.
function directRat(tape){
  let alpha=new Map([[256,O]]);
  for(let {x,b,e,ne,w,nw} of tape){
    let nxt=new Map(),g=rm(ne,b);
    const put=(k,v)=>nxt.set(k,ra(nxt.get(k)||Z,v));
    for(let [r,a] of alpha){
      let p=r===256?b:(r===x?ra(g,e):g),mass=rm(a,p);
      put(r,rm(nw,mass));put(x,rm(w,mass));
    }
    alpha=nxt;
  }
  return [...alpha.values()].reduce(ra,Z);
}
// Shared diagonal scale plus one sparse injection: exact nonnegative recurrence.
// Save last actual-key mass and common positive scale at that time, no subtractive total.
function lazy(tape,op,metadata=null){
  const {zero,one,add,mul,div,lift}=op;
  let N=one,A=zero,P=one,epoch=0,keys=new Map();
  for(let t of tape){
    const {x}=t,b=lift(t.b),e=lift(t.e),ne=lift(t.ne),w=lift(t.w),nw=lift(t.nw);
    const g=mul(ne,b),u=mul(nw,g),entry=keys.get(x);
    let ax=zero;
    if(entry&&entry.epoch===epoch)ax=mul(entry.mass,entry.P===P?one:div(P,entry.P));
    const E=add(add(mul(b,N),mul(g,A)),mul(e,ax));
    const v=add(mul(mul(nw,e),ax),mul(w,E));
    const N1=mul(mul(nw,b),N),A1=add(mul(u,A),v),x1=add(mul(u,ax),v);
    if(t.zero){epoch++;P=one;}else P=mul(P,u);
    keys.set(x,{mass:x1,P,epoch});N=N1;A=A1;
    if(metadata){metadata.epoch=epoch;metadata.maxKeys=Math.max(metadata.maxKeys||0,keys.size);}
  }
  return add(N,A);
}
const ratOp={zero:Z,one:O,lift:x=>x,add:ra,mul:rm,div:rd};
// p significant binary bits, independent directed endpoints. A value is m*2^e.
// Exponent is checked safe integer (arbitrary mathematical exponent, not IEEE range).
function intervalOps(p){
  check(Number.isSafeInteger(p)&&p>=2);
  const dz=[0n,0];
  const exp=e=>{check(Number.isSafeInteger(e),"dyadic exponent overflow");return e;};
  function norm(m,e,up){
    check(m>=0n);if(m===0n)return dz;
    let n=bitlen(m);
    if(n>p){const sh=BigInt(n-p);const q=m>>sh; m=q+(up&&m!==(q<<sh)?1n:0n);e=exp(e+n-p);
      if(bitlen(m)>p){check(m===(1n<<BigInt(p)));m>>=1n;e=exp(e+1);}
    }else if(n<p){m<<=BigInt(p-n);e=exp(e-(p-n));}
    return [m,e];
  }
  function fromRat(x,up){
    const [n,d]=x;if(!n)return dz;
    let s=p+bitlen(d)-bitlen(n)+1;check(Number.isSafeInteger(s));
    const a=s>=0?n<<BigInt(s):n, b=s<0?d<<BigInt(-s):d;
    let q=a/b;if(up&&a!==q*b)q++;
    return norm(q,-s,up);
  }
  function da(a,b,up){
    if(!a[0])return b;if(!b[0])return a;
    if(a[1]<b[1])[a,b]=[b,a];
    let diff=a[1]-b[1];check(Number.isSafeInteger(diff)&&diff>=0);
    let z;
    if(diff>=p)z=up?1n:0n;
    else{let sh=BigInt(diff);z=b[0]>>sh;if(up&&b[0]!==z<<sh)z++;}
    return norm(a[0]+z,a[1],up);
  }
  function dm(a,b,up){return !a[0]||!b[0]?dz:norm(a[0]*b[0],exp(a[1]+b[1]),up);}
  function dd(a,b,up){
    check(b[0]>0n,"nonpositive lower denominator");if(!a[0])return dz;
    const s=p+1,N=a[0]<<BigInt(s),D=b[0];let q=N/D;if(up&&N!==q*D)q++;
    return norm(q,exp(a[1]-b[1]-s),up);
  }
  function cmp(a,b){
    if(a[0]===0n||b[0]===0n)return a[0]>b[0]?1:(a[0]<b[0]?-1:0);
    return a[1]>b[1]?1:a[1]<b[1]?-1:a[0]>b[0]?1:a[0]<b[0]?-1:0;
  }
  function dr(a){return a[1]>=0?R(a[0]<<BigInt(a[1])):R(a[0],1n<<BigInt(-a[1]));}
  const lift=x=>[fromRat(x,false),fromRat(x,true)],
    add=(a,b)=>[da(a[0],b[0],false),da(a[1],b[1],true)],
    mul=(a,b)=>[dm(a[0],b[0],false),dm(a[1],b[1],true)],
    div=(a,b)=>[dd(a[0],b[1],false),dd(a[1],b[0],true)];
  const logd=a=>!a[0]?-Infinity:logBig(a[0])+a[1]*Math.LN2;
  return {zero:[dz,dz],one:lift(O),lift,add,mul,div,cmp,dr,logd,p,
    enclose:(I,x)=>rc(dr(I[0]),x)<=0&&rc(x,dr(I[1]))<=0};
}
function directInterval(tape,op){
  let alpha=new Map([[256,op.one]]);
  for(let t of tape){
    const {x}=t,b=op.lift(t.b),e=op.lift(t.e),ne=op.lift(t.ne),w=op.lift(t.w),nw=op.lift(t.nw),g=op.mul(ne,b);
    let nxt=new Map();
    const put=(k,v)=>nxt.set(k,op.add(nxt.get(k)||op.zero,v));
    for(let [r,a] of alpha){
      let p=r===256?b:(r===x?op.add(g,e):g),mass=op.mul(a,p);
      put(r,op.mul(nw,mass));put(x,op.mul(w,mass));
    }
    alpha=nxt;
  }
  return [...alpha.values()].reduce(op.add,op.zero);
}
function prodDocs(tapes,op,score){return tapes.reduce((a,t)=>op.mul(a,score(t,op)),op.one);}
function precisionFor(tapes,etaPow){
  // Contract eta=2^-etaPow natural-log scale. Use exact sufficient bound
  // B=sum[T(18T+17)+2+1], c_p<=2^(2-p); no empirical threshold.
  let B=0n;for(let tape of tapes){let t=BigInt(tape.length);B+=t*(18n*t+17n)+3n;}
  let n=bitlen(B===0n?0n:B-1n);return Math.max(2,2+n+etaPow);
}
function logBounds(I,op){return [op.logd(I[0]),op.logd(I[1])];}
function jsonD(I){return I.map(x=>[x[0].toString(),x[1]]);}
function xorshift(seed){let s=seed>>>0||1;return n=>{s^=s<<13;s^=s>>>17;s^=s<<5;return (s>>>0)%n;};}
function modelFixture(doc,order,den,emit,write){
  let base={};
  for(let t=0;t<doc.length;t++)for(let k=0;k<=Math.min(order,t);k++){
    let c=context(doc,t,k),r=base[c]||(base[c]={});let x=doc[t];r[x]=(r[x]||0)+1;
  }
  return {format:"raw-register-v1",order,denominator:den,base,emit,write};
}
function test(fixture){
  let nExact=0,nBounds=0,nEpoch=0;
  // Adversarial arithmetic boundaries including very disparate exponents and exact zero.
  for(let p of [2,3,8,16,32]){
    const op=intervalOps(p);
    for(let i=1;i<=40;i++){
      const a=R(i,i+3),b=R(1n,1n<<BigInt(p*i));
      const A=op.lift(a),B=op.lift(b);
      check(op.enclose(A,a)&&op.enclose(B,b));
      check(op.enclose(op.add(A,B),ra(a,b)));
      check(op.enclose(op.mul(A,B),rm(a,b)));
      check(op.enclose(op.div(A,B),rd(a,b)));
      nBounds+=5;
    }
  }
  for(let seed=1;seed<=36;seed++){
    const r=xorshift(seed),alphabet=2+seed%9,doc=Array.from({length:6+seed%19},()=>r(alphabet));
    const den=[2,16,1048576][seed%3],mid=Math.floor(den/2),emit=[{f:0,yes:[0,2,256],one:1,zero:2},{k:den-1},{k:seed%2?0:mid}],
      write=[{f:1,yes:[1,3,256],one:1,zero:2},{k:seed%2?den:den-1},{k:seed%3?0:mid}];
    let model=modelFixture(doc,seed%3,den,emit,write),tape=prep(model,doc);
    let d=directRat(tape),meta={},l=lazy(tape,ratOp,meta);check(rc(d,l)===0,"exact lazy mismatch");nExact++;nEpoch+=meta.epoch;
    for(let p of [8,16,precisionFor([tape],20)]){
      let op=intervalOps(p),I=lazy(tape,op),J=directInterval(tape,op);
      check(op.enclose(I,d)&&op.enclose(J,d),"score enclosure");nBounds+=2;
      // Test conservative natural-log error bound on small cases (diagnostic double logs).
      const T=tape.length,B=T*(18*T+17)+2,c=-Math.log1p(-Math.pow(2,1-p));
      const a=logBounds(I,op),z=rl(d);
      check(z-a[0]<=B*c+1e-8&&a[1]-z<=B*c+1e-8);
    }
  }
  // Actual checkpoint produced by the training agent, not an invented model.
  const docs=Array.from({length:fixture.repeat},()=>fixture.docs_before_repetition).flat();
  const models=[fixture.before,fixture.after],tapes=models.map(m=>docs.map(doc=>prep(m,doc)));
  const p=precisionFor(tapes[0],20),op=intervalOps(p);
  const exact=tapes.map(ts=>prodDocs(ts,ratOp,t=>directRat(t)));
  for(let i=0;i<2;i++){
    let q=prodDocs(tapes[i],ratOp,lazy);check(rc(q,exact[i])===0);nExact++;
  }
  const I=tapes.map(ts=>prodDocs(ts,op,lazy));
  for(let i=0;i<2;i++){check(op.enclose(I[i],exact[i]));nBounds++;}
  check(op.cmp(I[1][0],I[0][1])>0,"trained edit not certified");
  let ratRatio=rd(exact[1],exact[0]),ratio=op.div(I[1],I[0]);check(op.enclose(ratio,ratRatio));
  // Distinct exact tie: intentionally identical model, acceptance must not force improvement.
  check(op.cmp(I[0][0],I[0][1])<=0);
  let actual={docs:docs.length,bytes:docs.reduce((a,d)=>a+d.length,0),precision:p,
    beforeLog:rl(exact[0]),afterLog:rl(exact[1]),logRatio:rl(ratRatio),
    ratioBounds:jsonD(ratio),ratioLogBounds:logBounds(ratio,op),
    exactRatioBits:[bitlen(ratRatio[0]),bitlen(ratRatio[1])],strictAccepted:true};
  // Long sequence: tiny common scaling, zero/reset, nonuniform bytes.
  const r=xorshift(12345),d=Array.from({length:2048},()=>r(256)),
    m=modelFixture(d.slice(0,128),1,1048576,
      [{f:0,yes:[256,0,1],one:1,zero:2},{k:1048575},{k:524288}],
      [{f:1,yes:[256,5,7],one:1,zero:2},{k:1048576},{k:1048575}]);
  const tPrep=Date.now(),tape=prep(m,d),preparationMs=Date.now()-tPrep,
    pp=precisionFor([tape],20),P=intervalOps(pp),met={};
  let t=Date.now(),L=lazy(tape,P,met),lazyMs=Date.now()-t;
  t=Date.now();let D=directInterval(tape,P),directMs=Date.now()-t;
  check(P.cmp(L[0],D[1])<=0&&P.cmp(D[0],L[1])<=0,"disjoint interval");
  const d2=Array.from({length:20000},(_,i)=>i%7),m2=modelFixture(d2.slice(0,128),0,1048576,[{k:1048575}],[{k:1048575}]);
  t=Date.now();let tape2=prep(m2,d2),prep2Ms=Date.now()-t;
  let op2=intervalOps(precisionFor([tape2],20)),met2={};t=Date.now();let I2=lazy(tape2,op2,met2),lazy2Ms=Date.now()-t;
  check(I2[0][0]>0n&&I2[1][0]>0n);
  return {nExact,nBounds,nEpoch,actual,stress:{bytes:d.length,precision:pp,preparationMs,lazyMs,directMs,epoch:met.epoch,maxKeys:met.maxKeys,lazyLogBounds:logBounds(L,P),directLogBounds:logBounds(D,P),longBytes:d2.length,longPrecision:op2.p,longPreparationMs:prep2Ms,longLazyMs:lazy2Ms,longExponentBounds:[I2[0][1],I2[1][1]],longLogBounds:logBounds(I2,op2),longEpoch:met2.epoch,longKeys:met2.maxKeys}};
}
export {prep, directRat, lazy, ratOp, intervalOps, directInterval, prodDocs, precisionFor, jsonD, test};
export function scoreRawRegister(checkpoint,docs,{precision,etaPow}={}){
  const tapes=docs.map(doc=>prep(checkpoint,doc));
  if(precision===undefined){check(Number.isSafeInteger(etaPow)&&etaPow>=0,"supply precision or natural-log error target 2^-etaPow");precision=precisionFor(tapes,etaPow);}
  const op=intervalOps(precision),I=prodDocs(tapes,op,lazy);
  return {precision,bounds:jsonD(I),logBoundsDiagnostic:logBounds(I,op)};
}
export function certifyImprovement(oldModel,newModel,docs,{precision,etaPow}={}){
  const a=docs.map(doc=>prep(oldModel,doc)),b=docs.map(doc=>prep(newModel,doc));
  if(precision===undefined){check(Number.isSafeInteger(etaPow)&&etaPow>=0,"supply precision or target");precision=precisionFor(a,etaPow);}
  const op=intervalOps(precision),old=prodDocs(a,op,lazy),next=prodDocs(b,op,lazy);
  const relation=op.cmp(next[0],old[1])>0?"strictly_improves":op.cmp(old[0],next[1])>0?"strictly_worse":"unresolved_or_tie";
  return {precision,relation,old:jsonD(old),next:jsonD(next)};
}
if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href){
  if(!process.argv[2])throw Error("Usage: node verifier.mjs training_fixture.json");
  console.log(JSON.stringify(test(JSON.parse(fs.readFileSync(process.argv[2],"utf8"))),null,2));
}
