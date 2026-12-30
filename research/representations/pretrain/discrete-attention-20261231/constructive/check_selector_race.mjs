
function *product(vals,k,a=[]){if(!k){yield a;return}for(const x of vals)yield*product(vals,k-1,[...a,x])}
function race(times,quota,overhead=0){
  if(times.some(x=>x<=0)||quota.some(x=>x<=0))throw Error('positive test service');
  const s=times.map(()=>0);let n=0;
  while(true){let j=0;for(let h=1;h<s.length;h++)if(s[h]<s[j])j=h;
    const q=quota[n%quota.length];s[j]+=Math.min(q,times[j]-s[j]);n++;
    if(Math.max(...s)-Math.min(...s)>Math.max(...quota))throw Error('service lag');
    if(s[j]===times[j])return {j,s,W:s.reduce((a,b)=>a+b,0),N:n,wall:s.reduce((a,b)=>a+b,0)+overhead*n};
  }
}
function checkRace(){
 let c=0;for(const k of [2,3,4])for(const t of product([1,2,3,5,7],k))for(const q of [[1],[2],[4],[1,4,2],[4,1]]){
  const v=race(t,q,3),d=Math.max(...q),u=Math.min(...t);
  if(v.W>k*u+(k-1)*d||v.wall!==v.W+3*v.N)throw Error('bound');
  if(q.length===1&&v.wall>k*u+(k-1)*d+3*(k*u/d+k))throw Error('fixed-quantum bound');
  c++;
 }
 const counter=[10,1000,100000].map(x=>({opaqueAtomicFirstJob:x,fastest:1,ratio:x}));
 // Independent reset windows: deterministic commit-once can accept each with its own winner.
 const jobs=[[9,2],[2,9],[7,8]];const out=jobs.map(x=>race(x,[1,2],1));const useful=out.reduce((s,x)=>s+x.W,0);
 if(useful>2*jobs.reduce((s,x)=>s+Math.min(...x),0)+jobs.length*2)throw Error('window sum');
 return {durationSliceCases:c,atomicCounterexample:counter,windowWinners:out.map(z=>z.j),windowUseful:useful,oneResource:true};
}

console.log(checkRace());
