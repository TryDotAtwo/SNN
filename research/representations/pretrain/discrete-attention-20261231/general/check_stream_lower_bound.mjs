
function gcd(a,b){for(;b;){let c=a%b;a=b;b=c;}return a;}
function rat(a,b=1n){a=BigInt(a);b=BigInt(b);const g=gcd(a,b);return [a/g,b/g];}
function mul(a,b){const g=gcd(a[0],b[1]),h=gcd(b[0],a[1]);return [a[0]/g*(b[0]/h),a[1]/h*(b[1]/g)];}
function cmp(a,b){const d=a[0]*b[1]-a[1]*b[0];return d<0n?-1:d>0n?1:0;}
function power(a,n){let b=rat(1);for(;n;n=Math.floor(n/2)){if(n%2)b=mul(b,a);a=mul(a,a);}return b;}
function* comps(l,k,a=[]){if(k===1){yield [...a,l];return;}for(let i=0;i<=l;i++)yield*comps(l-i,k-1,[...a,i]);}
function primes(n){const p=[];for(let i=3;i<=n;i+=2)if(2*i>n+1&&!Array.from({length:Math.max(0,Math.floor(Math.sqrt(i))-1)},(_,j)=>j+2).some(j=>i%j===0))p.push(i);return p;}
function run(n,mm,ps,tail=[],out=false){
 const z=[1,2], c=[2,1]; // counts by [class1, class0] after fixed seed + S.
 let r=rat(1); const emit=tag=>{
   const label=tag==='h0'?1:0,write=(tag==='u'||tag==='h0')?0:1;
   r=mul(r,rat(c[label]*(z[0]+z[1]),z[label]*(c[0]+c[1])));
   z[write]++;c[write]++;
 };
 for(let i=1;i<n;i++){const idx=ps.indexOf(i+1);for(let j=0;j<(idx<0?0:mm[idx]);j++)emit('h1');emit('u');}
 for(const tag of tail)emit(tag);
 return out?{r,z,c}:r;
}
function exercise(){
 let comparisons=0,dists=0,z;for(const [n,l] of [[17,6],[23,8],[43,8]]){
 const p=primes(n);const ratios=new Set();
 for(const m of comps(l,p.length)){const v=run(n,m,p,[],true);let predicted=rat(n);for(let j=0;j<p.length;j++)predicted=mul(predicted,power(rat(p[j],p[j]-1),m[j]));
 if(cmp(v.r,predicted)||v.z[0]!==n||v.z[1]!==l+2||v.c[0]!==n+1||v.c[1]!==l+1)throw Error('prefix');
 const key=v.r.join('/');if(ratios.has(key))throw Error('collision');ratios.add(key);comparisons++;}dists+=ratios.size;
 } 
 const n=23,p=primes(n),l=8,lo=[6,0,0,2],hi=[6,0,1,1];
 let a=run(n,lo,p),b=run(n,hi,p);if(cmp(a,b)>=0)throw Error('ordered gains');
 let M=l+2;while(cmp(mul(rat(M,M-1),a),b)>=0)M++;
 const tail=Array(M-l-2).fill('h1');let neg=run(n,lo,p,tail),pos=run(n,hi,p,tail),minus=rat(M-1,M);let j=0;
 while(cmp(neg,rat(1))>=0){neg=mul(neg,minus);pos=mul(pos,minus);j++;}
 tail.push(...Array(j).fill('h0'));
 if(cmp(pos,rat(1))<=0||cmp(neg,run(n,lo,p,tail))||cmp(pos,run(n,hi,p,tail)))throw Error('suffix sign');
 return {prefixes:comparisons,distinct:dists,heldOnes:M-l-2,heldZeroes:j,oppositeStrictWinners:true};
}

console.log(exercise());
