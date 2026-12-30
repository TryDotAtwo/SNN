function suite(){
const B=2,M=2,empty=2; let asserts=0;
function reduce(A){return A.filter(([k],i)=>A.every(([z],j)=>z!==k||j<=i));}
function maxc(H,F){for(let i=H.length-1;i>=0;i--)if(F&(1<<H[i][0]))return H[i][1];return empty;}
function pre(g,F){let out=0;g.forEach((k,i)=>{if(F&(1<<k))out|=1<<i});return out;}
function out(H,s){return reduce(H.map(([k,v])=>[s.g[k],v]).concat(s.A));}
function row(s,F,L){if(!F){s.b+=L[empty];return;}if(s.D[F])s.D[F]=s.D[F].map((x,i)=>x+L[i]);else s.D[F]=L.slice();}
function single(o){let s={g:o.g,A:o.w<0?[]:[[o.w>>1,o.w&1]],b:0,D:{}};let F=1<<o.q,v=maxc(s.A,F); if(v!==empty)s.b=o.l[v];else row(s,pre(o.g,F),o.l); return s;}
function comp(a,b){let s={g:a.g.map(k=>b.g[k]),A:out(a.A,b),b:a.b+b.b,D:{...a.D}};for(let [k,L] of Object.entries(b.D)){let F=+k,v=maxc(a.A,F);if(v!==empty)s.b+=L[v];else row(s,pre(a.g,F),L);}return s;}
function evals(s,H){let v=s.b;for(let [k,L] of Object.entries(s.D))v+=L[maxc(H,+k)];return v;}
function round(H,o){let A=H.map(([k,v])=>[o.g[k],v]); if(o.w>=0)A.push([o.w>>1,o.w&1]);A=reduce(A);return [A,o.l[maxc(A,1<<o.q)]];}
function eq(a,b){if(JSON.stringify(a)!==JSON.stringify(b))throw Error(JSON.stringify({a,b}));asserts++;}
const ops=[];for(let f=0;f<4;f++)for(let w=-1;w<4;w++)for(let q=0;q<2;q++)ops.push({g:[f&1,f>>1],w,q,l:[(f+1)*(w+2)+q,2*(w+2)+q*f,1+3*q+f]});
const Hs=[[]];for(let k of [0,1])for(let c of [0,1]){Hs.push([[k,c]]);for(let d of [0,1])Hs.push([[k,c],[1-k,d]]);}
const obs=ops.map(single);let traces=0,reads=0;for(let i=0;i<40;i++)for(let j=0;j<40;j++){let ab=comp(obs[i],obs[j]);for(let k=0;k<40;k++){
let ls=comp(ab,obs[k]),rs=comp(obs[i],comp(obs[j],obs[k]));for(let h of Hs){let z=h,total=0;for(let n of [i,j,k]){let [nxt,val]=round(z,ops[n]);z=nxt;total+=val;reads++;}eq(evals(ls,h),total);eq(evals(rs,h),total);eq(out(h,ls),z);eq(out(h,rs),z);}traces++;}}
let T=64; const tokens=Array.from({length:T},(_,i)=>(i*i+7*i+Math.floor(i/3))%ops.length);
let tr=Array(2*T);for(let i=0;i<T;i++)tr[T+i]=obs[tokens[i]];for(let i=T-1;i>0;i--)tr[i]=comp(tr[i*2],tr[i*2+1]);
let candidates=0,maxr=0,edits=0;for(let id of new Set(tokens))for(let f=0;f<4;f++){let tree=tr.slice(); let g=[f&1,f>>1];let touched=new Set(),r=0;for(let i=0;i<T;i++)if(tokens[i]===id){tree[T+i]=single({...ops[id],g});r++;for(let x=(T+i)>>1;x;x>>=1)touched.add(x);}edits+=r+touched.size;maxr=Math.max(maxr,r);for(let node of [...touched].sort((a,b)=>b-a))tree[node]=comp(tree[2*node],tree[2*node+1]);for(let h of Hs){let z=h,total=0;for(let i of tokens){let [n,v]=round(z,i===id?{...ops[i],g}:ops[i]);z=n;total+=v;}eq(evals(tree[1],h),total);eq(out(h,tree[1]),z);}candidates++;}
return {ops:ops.length,histories:Hs.length,traces,reads,asserts,candidates,maxr,treeRebuiltNodes:edits,totalRebuildNodes:candidates*(2*T-1)};
}

function checkForest(){
function alg(B,m){
const e=m;
function latest(H,q){for(let i=H.length-1;i>=0;i--)if(H[i][0]===q)return H[i][1];return e;}
function round(H,o){let z=H.map(([k,v])=>[o.g[k],v]);if(o.w)z.push(o.w);let s=new Set(),keep=[];for(let i=z.length-1;i>=0;i--)if(!s.has(z[i][0])){s.add(z[i][0]);keep.push(z[i]);}keep.reverse();return [keep,o.q===null?0:o.l[latest(keep,o.q)]];}
function make(o){let ch=Array.from({length:B},()=>[]),D=Array(B).fill(null),term=Array.from({length:B},()=>[]);o.g.forEach((k,i)=>term[k].push(i));term=term.map(x=>x.length===0?-1:x.length===1?x[0]:(D.push(null),ch.push(x)-1));let b=0;if(o.q!==null){if(o.w&&o.w[0]===o.q)b=o.l[o.w[1]];else if(term[o.q]===-1)b=o.l[e];else D[term[o.q]]=o.l.slice();}return {g:o.g.slice(),A:o.w?[o.w.slice()]:[],term,ch,b,D};}
function comp(a,r){
let ch=a.ch.slice(),D=a.D.map(x=>x?.slice()||null),b=a.b+r.b;
let chi=r.ch.map(()=>-1),rank=r.ch.map(()=>-1),col=r.ch.map(()=>e);
for(let i=0;i<B;i++)chi[i]=a.term[i];a.A.forEach(([k,v],h)=>{rank[k]=h;col[k]=v;});
for(let u=B;u<r.ch.length;u++){let ids=[];for(let v of r.ch[u]){if(rank[v]>rank[u]){rank[u]=rank[v];col[u]=col[v];}if(chi[v]!==-1)ids.push(chi[v]);}if(ids.length===1)chi[u]=ids[0];if(ids.length>1){chi[u]=ch.length;ch.push(ids);D.push(null);}}
for(let u=0;u<r.ch.length;u++){let l=r.D[u];if(!l)continue;if(rank[u]!==-1)b+=l[col[u]];else if(chi[u]===-1)b+=l[e];else if(!D[chi[u]])D[chi[u]]=l.slice();else for(let i=0;i<=m;i++)D[chi[u]][i]+=l[i];}
let term=r.term.map(z=>z===-1?-1:chi[z]),g=a.g.map(x=>r.g[x]),seen=Array(B).fill(false),out=[];for(let j=r.A.length-1;j>=0;j--){const [k,v]=r.A[j];seen[k]=true;out.push([k,v]);}for(let j=a.A.length-1;j>=0;j--){let [k,v]=a.A[j];k=r.g[k];if(!seen[k]){seen[k]=true;out.push([k,v]);}}out.reverse();return {g,A:out,term,ch,b,D};
}
function ev(s,H){let rank=s.ch.map(()=>-1),v=s.ch.map(()=>e);H.forEach(([k,z],r)=>{rank[k]=r;v[k]=z;});for(let a=B;a<s.ch.length;a++)for(let b of s.ch[a])if(rank[b]>rank[a]){rank[a]=rank[b];v[a]=v[b];}let cost=s.b;s.D.forEach((L,k)=>{if(L)cost+=L[v[k]];});let out=H.map(([k,x])=>[s.g[k],x]).concat(s.A);out=out.filter(([k],i)=>!out.slice(i+1).some(([k2])=>k2===k));return [out,cost];}
return {make,comp,ev,round};}
let checks=0,largest=0,exhaustive=0,seed=17;function rnd(n){seed=(Math.imul(1664525,seed)+1013904223)>>>0;return Math.floor(seed/4294967296*n);}
function go(B,m,ops,Hs,assignment){const {make,comp,ev,round}=alg(B,m);const base=ops.map(make);
function chk(ns){let A=ns.map(i=>base[i]);let left=A.reduceRight((z,x)=>comp(x,z));while(A.length>1){let xs=[];for(let i=0;i<A.length;i+=2)xs.push(i+1===A.length?A[i]:comp(A[i],A[i+1]));A=xs;}let tree=A[0];for(let s of [left,tree]){if(s.ch.length>2*B-1)throw Error('size');largest=Math.max(largest,s.ch.length);}for(let h of Hs){let ref=h,cost=0;for(let n of ns){let [z,c]=round(ref,ops[n]);ref=z;cost+=c;}for(let s of [left,tree]){let z=ev(s,h);if(cost!==z[1]||JSON.stringify(ref)!==JSON.stringify(z[0]))throw Error('comp bug');checks++;}}}
assignment(chk);}
let B=2,m=2,ops=[];for(let f=0;f<4;f++)for(let w=-1;w<4;w++)for(let q=0;q<2;q++)ops.push({g:[f&1,f>>1],w:w<0?null:[w>>1,w&1],q,l:[(w+2)*(f+1)+q,f+q,w*w]});
let Hs=[[]];for(let x of [0,1])for(let v of [0,1]){Hs.push([[x,v]]);for(let v2 of [0,1])Hs.push([[x,v],[1-x,v2]]);}
go(B,m,ops,Hs,chk=>{for(let i=0;i<40;i++)for(let j=0;j<40;j++)for(let k=0;k<40;k++){chk([i,j,k]);exhaustive++;}});
let random=0;for(let [B,m] of [[3,3],[7,4],[11,3]]){let ops=Array.from({length:66},()=>({g:Array.from({length:B},()=>rnd(B)),w:rnd(3)?[rnd(B),rnd(m)]:null,q:rnd(4)?rnd(B):null,l:Array.from({length:m+1},()=>rnd(151)-75)}));
let Hs=Array.from({length:12},()=>{let order=Array.from({length:B},(_,i)=>i);for(let i=B-1;i>0;i--){let j=rnd(i+1);[order[j],order[i]]=[order[i],order[j]];}return order.slice(0,rnd(B+1)).map(k=>[k,rnd(m)]);});
go(B,m,ops,Hs,chk=>{for(let i=0;i<200;i++){chk(Array.from({length:1+rnd(31)},()=>rnd(ops.length)));random++;}});}
return {exhaustive,random,checks,largest};
}

process.stdout.write(JSON.stringify({explicit:suite(),forest:checkForest()},null,2)+'\n');
