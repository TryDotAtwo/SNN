
function sdPair(a,b){while(b){const c=a%b;a=b;b=c}return a}
function allPrimesBounded(u){const p=[];for(let x=2;x<=u;x++){let yes=true;for(let j=2;j*j<=x;j++)if(x%j===0){yes=false;break}if(yes)p.push(x)}return p}
function histRatio(factors,U){const primes=allPrimesBounded(U),e=Array(primes.length).fill(0);for(const [a,b] of factors){for(let k=0;k<primes.length;k++){let aa=a,bb=b;for(;aa%primes[k]===0;aa/=primes[k])e[k]++;for(;bb%primes[k]===0;bb/=primes[k])e[k]--;}}return {primes,e};}
function gamma(n){const s=n.toString(2);return '0'.repeat(s.length-1)+s}
function encode(e){return e.map(z=>gamma(Math.abs(z)+1)+(z?(z<0?'1':'0'):'')).join('')}
function decode(s,k){let i=0;const a=[];for(let j=0;j<k;j++){let n=0;while(s[i]==='0'){n++;i++}const x=parseInt(s.slice(i,i+n+1),2)-1;i+=n+1;const sign=x&&s[i++]==='1'?-1:1;a.push(sign*x)}if(i!==s.length)throw Error('bad Gamma');return a}
function bitTree(xs,lo,hi,j){
 if(hi-lo<=1)return Math.floor((xs[lo]??1)/2**j)%2;
 const mid=(lo+hi)>>1;let carry=0;
 for(let b=0;b<=j;b++){let col=carry;for(let a=0;a<=b;a++)col+=bitTree(xs,lo,mid,a)*bitTree(xs,mid,hi,b-a);
 if(b===j)return col%2;carry=col>>1;}
}
function testBasis(){
 const U=20;let cases=0,bitsChecked=0;const pr=allPrimesBounded(U);
 for(let a=1;a<=U;a++)for(let b=1;b<=U;b++){
 const ratios=[[a,b],[b%4+1,a%5+1],[a%3+1,b%3+1]],h=histRatio(ratios,U), bits=encode(h.e),e=decode(bits,h.e.length);
 if(e.some((x,i)=>x!==h.e[i]))throw Error('decode');
 const n=ratios.reduce((s,[a])=>s*BigInt(a),1n),d=ratios.reduce((s,[,b])=>s*BigInt(b),1n),g=sdPair(n,d);
 const pnum=h.primes.reduce((s,p,i)=>s*BigInt(p)**BigInt(Math.max(0,e[i])),1n);
 const pden=h.primes.reduce((s,p,i)=>s*BigInt(p)**BigInt(Math.max(0,-e[i])),1n);
 if(pnum*d!==pden*n||pnum!==n/g||pden!==d/g)throw Error('bad basis');
 cases++;
 }
 for(let a=1;a<8;a++)for(let b=1;b<8;b++)for(let c=1;c<4;c++){const x=[a,b,c];for(let j=0;j<8;j++){if(bitTree(x,0,x.length,j)!==((a*b*c>>j)&1))throw Error('bit');bitsChecked++;}}
 return {bases:cases,productBits:bitsChecked};
}

console.log(testBasis());
