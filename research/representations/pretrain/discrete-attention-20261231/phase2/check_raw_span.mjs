// Exact identities for already-seen raw byte spans. This script tests mechanics, not language quality.
class SpanPool {
  constructor(){this.bytes=[];this.pos=[];this.pairs=[];this.lookups=0;this.created=0;}
  push(b){if(!Number.isInteger(b)||b<0||b>255) throw Error('not a byte'); this.bytes.push(b);}
  id(j,i){
    if(i<0||!Number.isInteger(i)||!Number.isInteger(j)||j<0||i+2**j>this.bytes.length)throw Error('noncausal or invalid');
    if(j===0)return this.bytes[i]; let m=this.pos[j]??=new Map(); let v=m.get(i);if(v!==undefined)return v;
    const h=2**(j-1), a=this.id(j-1,i), b=this.id(j-1,i+h), k=a+','+b, pool=this.pairs[j]??=new Map();
    v=pool.get(k);if(v===undefined){v=pool.size;pool.set(k,v);this.created++;} m.set(i,v);return v;
  }
  key(i,end){let l=end-i;if(!Number.isSafeInteger(i)||!Number.isSafeInteger(end)||i<0||l<0||end>this.bytes.length) throw Error('noncausal or invalid');this.lookups++; if(!l)return '0';let j=Math.floor(Math.log2(l)),h=2**j;return [l,this.id(j,i),this.id(j,end-h)].join(':');}
}
function check(test){if(!test)throw Error('failed');}
function run(){
 let prefixes=0,decisionChecks=0,spanPairChecks=0,causalChecks=0,cacheEntries=0;
 // Complete all binary words <=7 with every possible causal prefix and every pair of its spans.
 for(let t=0;t<=7;t++)for(let seq=0;seq<2**t;seq++){
   const p=new SpanPool(),prev=new Map();
   for(let l=0;l<=t;l++){
     if(l)p.push((seq>>(l-1))&1);prefixes++;
     let r=[];
     for(let i=0;i<=l;i++)for(let j=i;j<=l;j++){const k=p.key(i,j),s=p.bytes.slice(i,j).join(','), a=i+':'+j;
       if(prev.has(a))check(prev.get(a)===k);prev.set(a,k);causalChecks++;r.push([k,s]);}
     for(const [a,b] of r)for(const [c,d] of r){check((a===c)===(b===d));spanPairChecks++;}
   }cacheEntries+=p.created;
 }
 // Raw finite alphabet {0,1,#}. Before the second #, 3-way uniform.
 // After that marker, probability of 1 is numerator/4, 3/4 if contents equal, 1/4 otherwise.
 // Verify at prediction time using literal parser state, independently of the diagonal formula.
 function lastRead(raw){const p=new SpanPool();let first=-1,second=-1;for(const x of raw){p.push(x);if(x===35&&first<0)first=p.bytes.length-1;else if(x===35&&second<0)second=p.bytes.length-1;}
   check(second===p.bytes.length-1&&first>=0);return p.key(0,first)===p.key(first+1,second)?3:1;}
 for(let L=1;L<=5;L++){const words=Array.from({length:2**L},(_,i)=>[...i.toString(2).padStart(L,'0')].map(c=>c.charCodeAt(0)));
  for(let i=0;i<words.length;i++)for(let j=0;j<words.length;j++){check(lastRead([...words[i],35,...words[j],35])===(i===j?3:1));decisionChecks++;}}
 return {prefixes,spanPairChecks,causalChecks,identityQueries:decisionChecks,internedPairCountsAcrossControlRuns:cacheEntries};
}
console.log(JSON.stringify(run()));