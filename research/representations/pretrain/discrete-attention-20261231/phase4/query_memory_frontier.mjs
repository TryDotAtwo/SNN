// No external dependencies. Exact integer workload masses, a common positive denominator omitted.
export function optimalAllocation(lengths, capacity, inclusion) {
  if (lengths.length !== inclusion.length || !Number.isSafeInteger(capacity) || capacity < 0 ||
      lengths.some(d => !Number.isSafeInteger(d)||d<0) || inclusion.some(w=>typeof w!=="bigint"||w<0n)) throw Error("bad input");
  const order=lengths.map((_,i)=>i).sort((i,j)=>inclusion[i]<inclusion[j]?1:inclusion[i]>inclusion[j]?-1:i-j);
  const keep=lengths.map(()=>0); let b=capacity;
  for(const i of order){keep[i]=Math.min(b,lengths[i]);b-=keep[i];}
  return {keep, weightedLoss:lengths.reduce((s,d,i)=>s+BigInt(d-keep[i])*inclusion[i],0n)};
}
function brute(d,B,w){let best=null;function go(i,b,c){if(i===d.length){if(best===null||c<best)best=c;return;}for(let k=0;k<=Math.min(d[i],b);k++)go(i+1,b-k,c+BigInt(d[i]-k)*w[i]);}go(0,B,0n);return best;}
let checks=0;
// arbitrary joint subset probability masses; nonuniform, zero, overlapping, multi-coordinate requests.
for(let a=0;a<=3;a++)for(let b=0;b<=3;b++)for(let c=0;c<=3;c++)for(let seed=0;seed<32;seed++){
 const d=[a,b,c], mass=Array.from({length:8},(_,s)=>BigInt((seed*(s+1)+s*s+1)%11));
 const w=d.map((_,i)=>mass.reduce((t,v,j)=>t+((j>>i)&1?v:0n),0n));
 for(let B=0;B<=a+b+c+1;B++){const r=optimalAllocation(d,B,w);if(r.weightedLoss!==brute(d,B,w))throw Error("allocation");checks++;}
}
console.log({checks});
