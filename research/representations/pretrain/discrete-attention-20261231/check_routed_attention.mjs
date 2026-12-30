// Exact sparse scoring of each individual write-route substitution.
// Node 20+: node check_routed_attention.mjs
// Integer loss values; the kernel uses no floating point loss approximation.
const transition = (a,s) => [s,1-s,0,1][a];
function direct(xs, routes, reads, ops, initial, costs, changed=-1, dest=-1) {
  const h=initial.slice(); let loss=0;
  for (let t=0;t<xs.length;t++){
    const x=xs[t]; loss+=costs[t][h[reads[x]]];
    const b=x===changed?dest:routes[x];
    h[b]=transition(ops[t],h[b]);
  }
  return loss;
}
function score(xs,routes,reads,ops,initial,costs) {
  const T=xs.length,A=routes.length,B=initial.length;
  const events=Array.from({length:B},()=>[]);
  for(let t=0;t<T;t++){
    const x=xs[t],r=reads[x],w=routes[x];
    if(r===w)events[r].push([t,ops[t],costs[t]]);
    else{events[r].push([t,0,costs[t]]);events[w].push([t,ops[t],[0,0]]);}
  }
  const toggles=Array.from({length:A},()=>Array(B).fill(0));
  let visits=0;
  for(let z=0;z<B;z++){
    const e=events[z],n=e.length;
    const suffix=Array.from({length:n+1},()=>[0,0]);
    for(let i=n-1;i>=0;i--)for(let s=0;s<2;s++)
      suffix[i][s]=e[i][2][s]+suffix[i+1][transition(e[i][1],s)];
    const parity=[0],resetIndex=[-1],resetValue=[0];
    for(let i=0;i<n;i++){
      const a=e[i][1];
      parity.push(parity[i]^(a===1?1:0));
      resetIndex.push(a>=2?i:resetIndex[i]);
      resetValue.push(a>=2?a-2:resetValue[i]);
    }
    const interval=(s,l,r)=>{
      const j=resetIndex[r];
      if(j>=l)return resetValue[r]^parity[r]^parity[j+1];
      return s^parity[r]^parity[l];
    };
    const last=Array(A).fill(0), state=Array(A).fill(initial[z]);
    let p=0;
    for(let t=0;t<T;t++){
      const x=xs[t]; visits++;
      // p counts baseline events strictly before t.
      const s=interval(state[x],last[x],p);
      const before=routes[x]===z?ops[t]:0;
      const after=routes[x]===z?0:ops[t];
      // No modification to current read cost, which is before the write.
      if(p<n&&e[p][0]===t)p++;
      const old=transition(before,s), neo=transition(after,s);
      toggles[x][z]+=suffix[p][neo]-suffix[p][old];
      last[x]=p;state[x]=neo;
    }
  }
  const delta=toggles.map((row,x)=>row.map((v,z)=>z===routes[x]?0:v+row[routes[x]]));
  return {delta,visits};
}
function run(){
  let pairs=0,sequences=0,visits=0,tests=0;
  // Exhaust small sequences and a diverse family of all-four-map controls.
  for(let word=0;word<3**6;word++){
    const xs=Array.from({length:6},(_,t)=>Math.floor(word/3**t)%3);sequences++;
    for(let mode=0;mode<16;mode++){
      const routes=[mode%3,(mode>>1)%3,(mode>>2)%3];
      const reads=[(mode+1)%3,(mode+2)%3,(mode>>2)%3];
      const ops=xs.map((x,t)=>(x+t+mode)%4);
      const initial=Array.from({length:3},(_,i)=>(mode>>i)&1);
      const costs=xs.map((x,t)=>[(x+t+mode)%7,(2*x+3*t+mode)%7]);
      const ref=direct(xs,routes,reads,ops,initial,costs);
      const out=score(xs,routes,reads,ops,initial,costs);
      if(out.visits!==3*xs.length)throw Error("unexpected sweep work");
      visits+=out.visits;tests++;
      for(let x=0;x<3;x++)for(let z=0;z<3;z++){
        const trueDelta=direct(xs,routes,reads,ops,initial,costs,x,z)-ref;
        if(out.delta[x][z]!==trueDelta)throw Error(JSON.stringify({xs,routes,reads,ops,initial,costs,x,z,fast:out.delta[x][z],trueDelta}));
        pairs++;
      }
    }
  }
  return {sequences,configurations:tests,candidate_replacements:pairs,slot_event_sweep_visits:visits,mismatches:0};
}
console.log(JSON.stringify(run()));
