// Exact finite observer histogram on a hash-consed straight-line grammar.
// Leaf is the exogenous observed event (oldRawContext, observedByte).
// All IDs are child-first. Independent docs reset their observer at entry.
function dag(docs) {
  const nodes=[], intern=new Map(), roots=[];
  const id=(key,val)=> {
    let i=intern.get(key); if(i!==undefined)return i;
    i=nodes.length; nodes.push(val); intern.set(key,i);return i;
  };
  for(const d of docs){
    let z=d.map((x,t)=>id("L/"+(t?d[t-1]:256)+"/"+x,{leaf:[t?d[t-1]:256,x]}));
    if(!z.length)continue;
    while(z.length>1) {
      const q=[];for(let i=0;i<z.length;i+=2)q.push(i+1<z.length?id("P/"+z[i]+"/"+z[i+1],{child:[z[i],z[i+1]]}):z[i]);
      z=q;
    } roots.push(z[0]);
  } return {nodes,roots};
}
function bump(m,k,w){m.set(k,(m.get(k)||0n)+w)}
function run(g,delta,K){
  const E=g.nodes.map(()=>new Map()), U=g.nodes.map(()=>new Map()), hist=new Map();
  let reached=0, leaves=0;
  function exit(v,s){
    if(E[v].has(s))return E[v].get(s);
    let j=g.nodes[v], z;
    if(j.leaf)z=delta(s,j.leaf[1]);
    else z=exit(j.child[1],exit(j.child[0],s));
    if(z<0||z>=K||!Number.isInteger(z))throw Error("state contract");
    E[v].set(s,z); reached++; return z;
  }
  for(const v of g.roots){exit(v,0);bump(U[v],0,1n)}
  for(let v=g.nodes.length-1;v>=0;v--){
    const j=g.nodes[v];
    for(const [s,w] of U[v]){
      if(j.leaf){const [p,x]=j.leaf;emit(hist,p,s,x,w);leaves++}
      else {const [a,b]=j.child;bump(U[a],s,w);bump(U[b],E[a].get(s),w)}
    }
  }return {hist,reached,leaves};
}
function emit(H,p,s,x,w) {
  let h=1;for(let j=7;j>=0;j--){const b=(x>>>j)&1;bump(H,p+"/"+h+"/"+s+"/"+b,w);h=2*h+b}
}
function direct(docs,delta){
  const hist=new Map();
  for(const d of docs){let s=0,p=256;for(const x of d){emit(hist,p,s,x,1n);s=delta(s,x);p=x}}
  return hist;
}
function same(a,b){return a.size===b.size&&[...a].every(([k,v])=>v===b.get(k))}
function test(){
 let seed=20261231, rand=n=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed%n}, checks=0;
 for(let r=1;r<=5;r++)for(let j=0;j<8;j++){
   const K=1<<r, alphabet=4+rand(8), T=Array.from({length:K},()=>Array.from({length:alphabet},()=>rand(K)));
   const pattern=Array.from({length:3+rand(8)},()=>rand(alphabet));
   let docs=[[], pattern, [...pattern,...pattern,...pattern],[...pattern,...pattern],...Array.from({length:3},()=>Array.from({length:4+rand(50)},()=>rand(alphabet)))];
   const z=run(dag(docs),(s,x)=>T[s][x],K), a=direct(docs,(s,x)=>T[s][x]);if(!same(a,z.hist))throw Error("mismatch");checks++;
 }
 const p=[1,2,3,4], d=Array.from({length:4096},(_,i)=>p[i%p.length]), z=run(dag([d,d]),(s,x)=>(s+x)&7,8);
 return {controls:checks,repeated:{bytes:8192,nodes:dag([d,d]).nodes.length,reachableEnteredPairs:z.reached,leafPairs:z.leaves}};
}
console.log(test());