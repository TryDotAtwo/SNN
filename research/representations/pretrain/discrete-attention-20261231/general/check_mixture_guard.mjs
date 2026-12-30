function check(){
const E=256, trans=(s,x)=>{let e=s>>1,h=s&1,k=(e>>(2*(2*h+x)))&3;return (2*e)+(k&1);};
// To be a proper conditional law, use ONE common forecast bit per state, not one emission per observed token.
const favored=s=>{const e=s>>1,h=s&1;return (e>>(4*h+1))&1;};
const weight=(s,x)=>favored(s)===x?3n:1n;let init=Array.from({length:E},(_,e)=>2*e),A=[...init],seen=new Set(A);for(let i=0;i<A.length;i++)for(let x=0;x<2;x++){let u=trans(A[i],x);if(!seen.has(u)){seen.add(u);A.push(u);}}
let c=new Int32Array(2*E),size=0;while(true){let kmap=new Map,d=new Int32Array(2*E);for(let s of A){let k=favored(s)+":"+c[trans(s,0)]+":"+c[trans(s,1)];if(!kmap.has(k))kmap.set(k,kmap.size);d[s]=kmap.get(k);}c=d;if(size===kmap.size)break;size=kmap.size;}
let rep=[];for(let s of A)rep[c[s]]=s;let initc=[...new Set(init.map(s=>c[s]))],D=initc.length,H=8,raw=initc.map(q=>rep[q]),mixChecks=0,total=0n,shtarkov=0n,minCoverNumer=null,minCoverDen=null,DP=4n**BigInt(H);
function explore(depth,masses,rawStates,rawNumer){let Z=rawNumer.reduce((a,b)=>a+b,0n),agg=[...masses.values()].reduce((a,b)=>a+b,0n);if(agg!==Z)throw Error("bad class aggregation");mixChecks++;if(depth===H){let best=rawNumer.reduce((a,b)=>a>b?a:b,0n);if(Z<best)throw Error("bad regret");total+=Z;shtarkov+=best;if(minCoverNumer===null||Z*minCoverDen<minCoverNumer*best){minCoverNumer=Z;minCoverDen=best;}return;}
for(let x=0;x<2;x++){let ms=new Map;for(let [q,m] of masses){let s=rep[q],q2=c[trans(s,x)];ms.set(q2,(ms.get(q2)||0n)+m*weight(s,x));}let ss=rawStates.map(s=>trans(s,x)),ww=rawNumer.map((m,i)=>m*weight(rawStates[i],x));explore(depth+1,ms,ss,ww);}}
explore(0,new Map(initc.map(q=>[q,1n])),raw,raw.map(()=>1n));if(total!==BigInt(D)*DP)throw Error("normalization");
return {hypothesesBeforeQuotient:E,globallyDistinctInitialForecasts:D,reachablePredictiveClasses:size,prefixMassComparisons:mixChecks,horizon:H,shtarkovNumer:shtarkov.toString(),shtarkovDen:DP.toString(),fixedHorizonOptimalRegretBits:Math.log2(Number(shtarkov)/Number(DP)),observedWorstMixtureRegretBits:Math.log2(D*Number(minCoverDen)/Number(minCoverNumer)),uniformBoundBits:Math.log2(D)};}

console.log(JSON.stringify(check(),null,2));