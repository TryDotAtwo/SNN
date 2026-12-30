function verify(){
const E=256,N=512;function trans(s,x){let e=s>>1,h=s&1,k=(e>>(2*(2*h+x)))&3;let y=k>>1;return {t:(e<<1)+(k&1),y,l:y!==x?1:0};}
const I=Array.from({length:E},(_,i)=>2*i), S=[...I], reach=new Set(S);
for(let i=0;i<S.length;i++)for(let x=0;x<2;x++){let t=trans(S[i],x).t;if(!reach.has(t)){reach.add(t);S.push(t);}}
let c=new Int32Array(N),size=0,rounds=0;
while(true){let groups=new Map(),d=new Int32Array(N);for(let s of S){let key=[0,1].map(x=>{let a=trans(s,x);return [a.y,a.l,c[a.t]].join(",");}).join(";");if(!groups.has(key))groups.set(key,groups.size);d[s]=groups.get(key);}c=d;rounds++;if(size===groups.size)break;size=groups.size;}
function independentlyDifferent(s0,t0){let seen=new Set([s0*N+t0]),Q=[[s0,t0]];for(let k=0;k<Q.length;k++){let [s,t]=Q[k];for(let x=0;x<2;x++){let u=trans(s,x),v=trans(t,x);if(u.y!==v.y||u.l!==v.l)return true;let i=u.t*N+v.t;if(!seen.has(i)){seen.add(i);Q.push([u.t,v.t]);}}}return false;}
let pairChecks=0;for(let i=0;i<S.length;i++)for(let j=i;j<S.length;j++){let s=S[i],t=S[j];if(independentlyDifferent(s,t)===(c[s]===c[t]))throw Error("state equivalence mismatch");pairChecks++;}
let reps=[];for(let s of S)if(reps[c[s]]===undefined)reps[c[s]]=s;
let words=0,scores=0,steps=0,abstractSteps=0;for(let n=0;n<=8;n++)for(let w=0;w<(1<<n);w++){let xs=Array.from({length:n},(_,i)=>(w>>i)&1),cache=new Map();
function V(t,q){if(t===n)return 0;let k=t*size+q;if(!cache.has(k)){let a=trans(reps[q],xs[t]);cache.set(k,a.l+V(t+1,c[a.t]));}return cache.get(k);}
for(let s0 of I){let s=s0,cost=0;for(let x of xs){let a=trans(s,x);s=a.t;cost+=a.l;}if(cost!==V(0,c[s0]))throw Error("counterfactual score mismatch");scores++;}words++;steps+=E*n;abstractSteps+=cache.size;}
return {E,reachable:S.length,quotientSize:size,rounds,pairChecks,words,scores,steps,abstractSteps};}

console.log(JSON.stringify(verify(),null,2));
