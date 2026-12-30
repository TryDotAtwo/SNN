
"use strict";
// Synthetic exact integer evidence DAG. All candidate edits shared by declared
// parameter-group occurrences; omitted byte mass makes each row a normalized full kernel.
// D is one common denominator per consumed byte. No timing claim for real GPU or LM.
const now=()=>Date.now();
function assert(c,m="assertion"){if(!c)throw Error(m);}
const abs=x=>x<0n?-x:x, min=(a,b)=>a<b?a:b, max=(a,b)=>a>b?a:b;
function rng(seed){let x=seed>>>0||1;return n=>{x^=x<<13;x^=x>>>17;x^=x<<5;return (x>>>0)%n;}}
const mkStats=()=>({edgeVisits:0,sparseVisits:0,rowVisits:0,bigMuls:0,bigAdds:0,rankCompares:0,queryCount:0});
function prodadd(a,b,c,q){q.bigMuls++;q.bigAdds++;return a+b*c;}
function add(a,b,q){q.bigAdds++;return a+b;}
function graph(T,S,d,D,P,mode,seed){
  assert(d<=S && D>=6*d && P>0);
  let r=rng(seed), edges=[], rows=Array.from({length:T*S},()=>[]), by=Array.from({length:P},()=>[]);
  for(let t=0;t<T;t++)for(let s=0;s<S;s++){
    // unique destinations; row retains explicit slack for unobserved symbols
    const dest0=r(S);
    for(let j=0;j<d;j++){
      let idx=edges.length, u=t*S+s, v=(t+1)*S+(dest0+j)%S;
      let w=1+r(4);
      let par=mode==="localized"? (t*P+Math.floor((s*d+j)*P/(S*d)))%(P*T):
              mode==="recurrent"? (s*d+j)%P: r(P);
      // localized parameter IDs per layer, P groups each
      if(par>=by.length)by.length=par+1;
      if(!by[par])by[par]=[];
      by[par].push(idx);
      rows[u].push(idx);
      edges.push({u,v,w,t});
    }
  }
  // Candidate +/- categorical weight changes at ALL occurrences of this parameter.
  // Some groups change mixed signs (a deterministic typed group rule, not score-informed).
  const deltas=[[]];
  for(let k=0;k<by.length;k++)if(by[k]&&by[k].length){
    for(let sign of [-1,1])deltas.push(by[k].map((i,j)=>[i,sign*((k%3===0 && j%2===0)?-1:1)]));
  }
  return {T,S,d,D,V:(T+1)*S,edges,rows,deltas};
}
function forward(G,delta,q){
  const changes=new Map(delta); q.sparseVisits+=delta.length;
  // Rolling per-layer direct replay, identical graph/support input; winner-only output.
  let a=Array(G.S).fill(0n);a[0]=1n;
  for(let t=0;t<G.T;t++){
    let b=Array(G.S).fill(0n);
    for(let s=0;s<G.S;s++){
      let u=t*G.S+s; q.rowVisits++;
      for(let i of G.rows[u]){q.edgeVisits++;
        const e=G.edges[i], w=e.w+(changes.get(i)||0);
        b[e.v%G.S]=prodadd(b[e.v%G.S],a[s],BigInt(w),q);
      }
    }
    a=b;
  }
  let z=0n; for(let v of a)z=add(z,v,q);return z;
}

function baseOnly(G,q){
  const a=Array(G.V).fill(0n),beta=Array(G.V).fill(0n);a[0]=1n;
  for(let p=G.T*G.S;p<G.V;p++)beta[p]=1n;
  for(let e of G.edges){q.edgeVisits++;a[e.v]=prodadd(a[e.v],a[e.u],BigInt(e.w),q);}
  for(let p=G.T*G.S-1;p>=0;p--){
    q.rowVisits++;for(let i of G.rows[p]){
      q.edgeVisits++;let e=G.edges[i];beta[p]=prodadd(beta[p],BigInt(e.w),beta[e.v],q);
    }
  }
  return {a,beta,z:beta[0]};
}
function windowForward(G,delta,C,q){
  if(delta.length===0)return C.z;
  const changes=new Map();let first=G.T,last=-1;
  for(let [i,x] of delta){
    q.sparseVisits++;changes.set(i,x);
    first=Math.min(first,G.edges[i].t);last=Math.max(last,G.edges[i].t);
  }
  let a=C.a.slice(first*G.S,(first+1)*G.S);
  for(let t=first;t<=last;t++){
    let b=Array(G.S).fill(0n);
    for(let s=0;s<G.S;s++){
      q.rowVisits++;
      let u=t*G.S+s;
      for(let i of G.rows[u]){
        q.edgeVisits++;const e=G.edges[i],w=e.w+(changes.get(i)||0);
        b[e.v%G.S]=prodadd(b[e.v%G.S],a[s],BigInt(w),q);
      }
    }
    a=b;
  }
  let z=0n;
  for(let s=0;s<G.S;s++)z=prodadd(z,a[s],C.beta[(last+1)*G.S+s],q);
  return z;
}
function exactWindowAll(G,q){
  const C=baseOnly(G,q),exact=G.deltas.map(d=>windowForward(G,d,C,q));
  let lead=0;
  for(let i=1;i<exact.length;i++)if(cmp(exact[i],i,exact[lead],lead,q)>0)lead=i;
  return {lead,score:exact[lead],exact};
}
function common(G,q){
  const {edges,rows,D,V,T,S,deltas}=G;
  const cen=edges.map(e=>e.w), high=cen.slice(), dm=edges.map(()=>0);
  const rowB=rows.map(ids=>ids.reduce((s,i)=>s+edges[i].w,0));
  q.edgeVisits+=edges.length; q.rowVisits+=rows.length;
  for(let v of rowB)assert(v<=D);
  // All actual candidate changes, including new/deleted edges, are in deltas.
  // This pass validates changed rows and computes safe group envelopes.
  for(let delta of deltas){
    let seen=new Set(), rs=new Map();
    for(let [i,x] of delta){q.sparseVisits++;
      assert(!seen.has(i)&&i>=0&&i<edges.length&&x!==0);
      seen.add(i);
      const e=edges[i], w=e.w+x;assert(w>=0);
      rs.set(e.u,(rs.get(e.u)||0)+x);
      cen[i]=Math.min(cen[i],w);high[i]=Math.max(high[i],w);
      dm[i]=Math.max(dm[i],Math.abs(x));
    }
    for(let [u,x] of rs){q.rowVisits++;assert(0<=rowB[u]+x&&rowB[u]+x<=D);}
  }
  const a=Array(V).fill(0n), beta=Array(V).fill(0n), u=Array(V).fill(0n), b=Array(V).fill(0n);
  a[0]=1n;for(let p=0;p<V;p++){beta[p]=G.terminal?G.terminal[p]:(p>=T*S?1n:0n);u[p]=beta[p];}
  for(let e of edges){q.edgeVisits++;a[e.v]=prodadd(a[e.v],a[e.u],BigInt(e.w),q);}
  for(let p=T*S-1;p>=0;p--){
    q.rowVisits++;
    let cl=0, cup=0n, extra=0n, mx=0n;
    for(let i of rows[p]){q.edgeVisits++;
      const e=edges[i], v=e.v;
      beta[p]=prodadd(beta[p],BigInt(e.w),beta[v],q);
      cl+=cen[i];cup=prodadd(cup,BigInt(cen[i]),u[v],q);
      extra=prodadd(extra,BigInt(high[i]-cen[i]),u[v],q);
      mx=max(mx,u[v]);
      b[p]=prodadd(b[p],BigInt(e.w),b[v],q);
      b[p]=prodadd(b[p],BigInt(dm[i]),u[v],q);
    }
    q.bigMuls++;
    u[p]=add(u[p],add(cup,min(extra,BigInt(D-cl)*mx),q),q);
  }
  let z=0n;for(let p=0;p<V;p++){const rho=G.terminal?G.terminal[p]:(p>=T*S?1n:0n);if(rho!==0n)z=prodadd(z,a[p],rho,q);}
  assert(z===beta[0]&&z<=u[0]);
  return {a,beta,u,b,z};
}
function interval(G,C,delta,q){
  let dl=0n, rad=0n, layer=null, singleCut=true, positive=true,negative=true;
  for(let [i,x] of delta){
    q.sparseVisits++;
    const e=G.edges[i];
    if(layer===null)layer=e.t;if(layer!==e.t)singleCut=false;
    if(x>0)negative=false;else positive=false;
    q.bigMuls++;const g=C.a[e.u]*BigInt(x);
    dl=prodadd(dl,g,C.beta[e.v],q);
    rad=prodadd(rad,abs(g),C.b[e.v],q);
  }
  // One transition layer is a cut: all paths meet at most one changed occurrence.
  if(singleCut)rad=0n;
  // With same-sign deltas the exact second-order remainder is nonnegative.
  const center=add(C.z,dl,q);
  let lo=max(0n,(positive||negative)?center:center-rad);
  let hi=min(C.u[0],center+rad);
  if(positive)lo=max(lo,C.z);if(negative)hi=min(hi,C.z);
  assert(lo<=hi,"invalid interval");
  return {lo,hi,center,rad};
}
function cmp(a,i,b,j,q){if(q)q.rankCompares++;return a>b?1:(a<b?-1:(i<j?1:(i>j?-1:0)));}
function select(G,C,ints,q,needScore){
  let lo=ints.map(x=>x.lo), hi=ints.map(x=>x.hi);
  let lead=0;
  for(let i=1;i<lo.length;i++)if(cmp(lo[i],i,lo[lead],lead,q)>0)lead=i;
  const und=lo.map((x,i)=>i).filter(i=>lo[i]!==hi[i]).sort((i,j)=>cmp(hi[j],j,hi[i],i,q));let p=0;
  while(p<und.length){
    const i=und[p], j=(i===lead)?und[p+1]:i;
    if(j===undefined||cmp(hi[j],j,lo[lead],lead,q)<=0){
      if(!needScore||lo[lead]===hi[lead])break;
      // Need exact winning score (consumer may not accept just its ID). Query it.
      assert(i===lead);let z=windowForward(G,G.deltas[i],C,q);q.queryCount++;
      assert(lo[i]<=z&&z<=hi[i]);lo[i]=hi[i]=z;break;
    }
    let z=windowForward(G,G.deltas[i],C,q);q.queryCount++;
    assert(lo[i]<=z&&z<=hi[i],"certificate unsound");
    lo[i]=hi[i]=z;if(cmp(z,i,lo[lead],lead,q)>0)lead=i;
    p++;
  }
  for(let i=0;i<lo.length;i++)if(i!==lead)assert(cmp(lo[lead],lead,hi[i],i,q)>=0,"wrong rank stop");
  if(needScore)assert(lo[lead]===hi[lead],"missing winner score");
  return {lead,score:lo[lead],lo,hi};
}
function exactAll(G,q){
  let exact=G.deltas.map(delta=>forward(G,delta,q)), lead=0;
  for(let i=1;i<exact.length;i++)if(cmp(exact[i],i,exact[lead],lead,q)>0)lead=i;
  return {lead,score:exact[lead],exact};
}
// Signed all-order residual event graph. Cached common transfer rows, charged.
function eventClosure(G,C,q){
  const cache=new Map();
  function transfer(source,target){
    if(source>target)return 0n;
    if(source===target)return 1n;
    if(!cache.has(source)){
      const v=Array(G.V).fill(0n);v[source]=1n;
      for(let e of G.edges){q.edgeVisits++;if(e.u>=source)v[e.v]=prodadd(v[e.v],v[e.u],BigInt(e.w),q);}
      cache.set(source,v);
    }
    return cache.get(source)[target];
  }
  function evalDelta(delta){
    let d=delta.slice().sort((a,b)=>a[0]-b[0]), f=[], z=C.z;
    for(let k=0;k<d.length;k++){
      q.sparseVisits++;const [i,x]=d[k], e=G.edges[i];let prefix=C.a[e.u];
      for(let j=0;j<k;j++){
        q.sparseVisits++;prefix=prodadd(prefix,f[j],transfer(G.edges[d[j][0]].v,e.u),q);
      }
      q.bigMuls++;f.push(prefix*BigInt(x));z=prodadd(z,f[k],C.beta[e.v],q);
    }
    return z;
  }
  return {evalDelta,cache};
}
// Two-policy exact query race for fixed tie priority, independent closed intervals,
// exact positive scalar additive query costs. Shared real cache, virtual full charge.
const rankCmp=(v,i,w,j)=>cmp(v,i,w,j,null);
function certWinner(L,U){
  let a=0;for(let i=1;i<L.length;i++)if(rankCmp(L[i],i,L[a],a)>0)a=i;
  for(let i=0;i<L.length;i++)if(i!==a&&rankCmp(U[i],i,L[a],a)>0)return -1;
  return a;
}
function makePolicy(L,U,skip){
  const lo=L.slice(),hi=U.slice();let virtual=0;
  return {
    next(){
      const win=certWinner(lo,hi);if(win>=0)return {win};
      let j=-1;for(let i=0;i<lo.length;i++)if(i!==skip&&lo[i]!==hi[i]&&(j<0||rankCmp(hi[i],i,hi[j],j)>0))j=i;
      if(j<0){assert(skip>=0&&lo[skip]!==hi[skip]);j=skip;}
      return {j,virtual};
    },
    update(j,v,c){assert(lo[j]<=v&&v<=hi[j]);lo[j]=hi[j]=v;virtual+=c;},
  };
}
function twoPolicy(L,U,X,cost){
  let a=0;for(let i=1;i<L.length;i++)if(rankCmp(L[i],i,L[a],a)>0)a=i;
  const P=[makePolicy(L,U,-1),makePolicy(L,U,a)],cache=new Map();
  let paid=0,virtual=[0,0];
  while(true){
    const a0=P[0].next(),a1=P[1].next();
    if(a0.win!==undefined||a1.win!==undefined)return {win:a0.win??a1.win,paid,queries:cache.size,virtual};
    let idx=a0.virtual+cost[a0.j]<=a1.virtual+cost[a1.j]?0:1;
    let j=idx===0?a0.j:a1.j;
    if(!cache.has(j)){cache.set(j,X[j]);paid+=cost[j];}
    virtual[idx]+=cost[j];P[idx].update(j,cache.get(j),cost[j]);
  }
}
function oracleCertCost(L,U,X,cost){
  let win=0;for(let i=1;i<L.length;i++)if(rankCmp(X[i],i,X[win],win)>0)win=i;
  let best=Infinity;
  for(let B=0;B<(1<<L.length);B++){
    let l=L.slice(),u=U.slice(),c=0;
    for(let i=0;i<L.length;i++)if(B>>i&1){l[i]=u[i]=X[i];c+=cost[i];}
    if(certWinner(l,u)===win)best=Math.min(best,c);
  }
  return {win,best};
}

function forwardTerminal(G,delta){
  const changes=new Map(delta),a=Array(G.V).fill(0n);a[0]=1n;
  for(let i=0;i<G.edges.length;i++){let e=G.edges[i];a[e.v]+=a[e.u]*BigInt(e.w+(changes.get(i)||0));}
  return a.reduce((z,v,p)=>z+v*G.terminal[p],0n);
}
function partialGraph(G,F,upper){
  const edges=G.edges.map(e=>({...e,w:F.has(e.u)?0:e.w})),
    deltas=G.deltas.map(d=>d.filter(([i])=>!F.has(G.edges[i].u)));
  // This generator's model contract is observed row mass <= 5*d / D.
  // This bound is not inferred from a chosen winner or unseen full score.
  const terminal=Array(G.V).fill(0n);
  for(let p=G.T*G.S;p<G.V;p++)terminal[p]=1n;
  if(upper)for(let p of F)terminal[p]=BigInt(5*G.d)**BigInt(G.T-Math.floor(p/G.S));
  return {...G,edges,deltas,terminal};
}
function partialChecks(){
  let n=0;
  for(let seed=1;seed<=20;seed++){
    const G=graph(5+seed%4,4+seed%3,2,16,5,"scattered",seed);
    const exact=exactAll(G,mkStats()).exact;
    let F=new Set();for(let p=G.S;p<G.T*G.S;p++)if((p*7+seed)%5===0)F.add(p);
    let prev=null;
    for(let r=0;r<3;r++){
      const Gl=partialGraph(G,F,false),Gu=partialGraph(G,F,true);
      const Cl=common(Gl,mkStats()),Cu=common(Gu,mkStats());
      const bounds=[];
      for(let i=0;i<G.deltas.length;i++){
        let l=forwardTerminal(Gl,Gl.deltas[i]),u=forwardTerminal(Gu,Gu.deltas[i]);
        let Il=interval(Gl,Cl,Gl.deltas[i],mkStats()),Iu=interval(Gu,Cu,Gu.deltas[i],mkStats());
        assert(Il.lo<=l&&l<=Il.hi&&Iu.lo<=u&&u<=Iu.hi&&l<=exact[i]&&exact[i]<=u);
        if(prev)assert(prev[i][0]<=l&&u<=prev[i][1],"partial refinement not monotone");
        bounds.push([l,u]); n++;
      }
      prev=bounds;
      F=new Set([...F].filter((p,i)=>r===0&&i%2===0));
    }
  }
  return n;
}
function checks(){
  let tests=0,closure=0,zeroCuts=0,noPrune=0;
  for(let seed=1;seed<=20;seed++)for(let mode of ["localized","scattered","recurrent"]){
    const G=graph(4+seed%4,4+seed%3,2,16,2+seed%4,mode,seed),q=mkStats(),C=common(G,q);
    // Add an explicit deletion. Creation is tested separately below.
    const zidx=seed%G.edges.length, old=G.edges[zidx].w;
    // Fresh support list for a deletion and several joint mixed edits.
    G.deltas.push([[zidx,-old]]);
    const C2=common(G,q), event=eventClosure(G,C2,q), exact=exactAll(G,mkStats());
    const wx=exactWindowAll(G,mkStats());assert(exact.exact.every((x,i)=>x===wx.exact[i]));
    const I=G.deltas.map(d=>interval(G,C2,d,q));
    for(let i=0;i<G.deltas.length;i++){
      let x=exact.exact[i];assert(I[i].lo<=x&&x<=I[i].hi);tests++;
      assert(event.evalDelta(G.deltas[i])===x,"closure mismatch");closure++;
      if(I[i].lo===I[i].hi)zeroCuts++;
    }
    let res=select(G,C2,I,q,true);assert(res.lead===exact.lead&&res.score===exact.score);
  }
  // Explicit support creation: a formerly zero (baseline absent) edge becomes positive.
  let G=graph(3,3,2,16,2,"scattered",12);
  G.edges[0].w=0;G.deltas=[[],[[0,3]],[[1,-G.edges[1].w]],[[0,2],[1,-1]],[[0,1],[2,-1],[4,1]]];
  let q=mkStats(),C=common(G,q),event=eventClosure(G,C,q),ex=exactAll(G,mkStats());
  for(let i=0;i<G.deltas.length;i++){let z=ex.exact[i],I=interval(G,C,G.deltas[i],q);assert(I.lo<=z&&z<=I.hi);assert(event.evalDelta(G.deltas[i])===z);tests++;closure++;}
  // Exhaustive valid intervals over 0,1,2 with all true scores, 3 candidates; several strictly positive cost vectors.
  let triples=[];for(let l=0;l<=2;l++)for(let u=l;u<=2;u++)for(let x=l;x<=u;x++)triples.push([l,u,x]);
  let raceN=0,worst=0;
  for(let A of triples)for(let B of triples)for(let C of triples)for(let cost of [[1,1,1],[1,3,9],[9,1,3],[3,9,1]]){
    let X=[A[2],B[2],C[2]],L=[A[0],B[0],C[0]],U=[A[1],B[1],C[1]];
    let r=twoPolicy(L,U,X,cost),o=oracleCertCost(L,U,X,cost);
    assert(r.win===o.win && r.paid<=2*o.best,"race certificate violation");
    if(o.best)worst=Math.max(worst,r.paid/o.best);raceN++;
  }
  return {tests,closure,zeroCuts,raceN,worst,partialChecks:partialChecks()};
}
function bench(){
  let out=[];
  // Predeclared sweep over candidate density and support locality. All inputs are synthetic controls.
  const cases=[
    [24,16,4,32,2,"localized"],
    [64,24,4,32,4,"localized"],
    [24,16,4,32,32,"scattered"],
    [48,24,4,32,128,"scattered"],
    [48,24,4,32,384,"scattered"],
    [48,24,4,32,16,"recurrent"],
    [96,24,4,32,16,"recurrent"]
  ];
  for(let spec of cases){
    let G=graph(...spec,11237);
    let aq=mkStats(), eq=mkStats(), wq=mkStats(), aa,ee,ww;
    let times={all:[],cert:[],window:[]};
    for(let rep=0;rep<=3;rep++){
      const direct=()=>{let q=mkStats(),t=now(),res=exactAll(G,q);if(rep)times.all.push(now()-t);eq=q;ee=res;};
      const cert=()=>{let q=mkStats(),t=now(),C=common(G,q),I=G.deltas.map(d=>interval(G,C,d,q)),s=select(G,C,I,q,true);if(rep)times.cert.push(now()-t);aq=q;aa={s,I,C};};
      const win=()=>{let q=mkStats(),t=now(),res=exactWindowAll(G,q);if(rep)times.window.push(now()-t);wq=q;ww=res;};
      if(rep%2){cert();win();direct();}else{direct();win();cert();}
      assert(aa.s.lead===ee.lead&&aa.s.score===ee.score&&ww.exact.every((x,i)=>x===ee.exact[i]));
      for(let i=0;i<ee.exact.length;i++)assert(aa.I[i].lo<=ee.exact[i]&&ee.exact[i]<=aa.I[i].hi);
    }
    let median=x=>x.slice().sort((a,b)=>a-b)[1];
    let support=G.deltas.reduce((a,b)=>a+b.length,0);
    // Dominant exact integer arithmetic and structural ledger reported separately.
    // BigInt coefficient bit-width depends on T; no extrapolation to GPU time.
    out.push({spec,edges:G.edges.length,candidates:G.deltas.length,support,
      direct: eq,window:wq,cert:aq,
      exactInitial:aa.I.filter(x=>x.lo===x.hi).length,
      distinctReplayQueries:aq.queryCount,
      structuralRatio:(eq.edgeVisits+eq.sparseVisits+eq.rowVisits)/(aq.edgeVisits+aq.sparseVisits+aq.rowVisits),
      mulRatio:eq.bigMuls/aq.bigMuls,windowMulRatio:wq.bigMuls/aq.bigMuls,
      medianMs:{all:median(times.all),window:median(times.window),cert:median(times.cert)},rawMs:times});
  }
  return out;
}
function report(){return {checks:checks(),bench:bench()};}
console.log(JSON.stringify(report(),null,2));
