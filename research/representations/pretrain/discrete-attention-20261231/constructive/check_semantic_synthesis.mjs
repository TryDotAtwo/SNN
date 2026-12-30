function synthesizeDemo(){
const es=256;const T=(s,x)=>{let e=s>>1,h=s&1;return (2*e)+((e>>(2*(2*h+x)))&1);};
const P=s=>((s>>1)>>(4*(s&1)+1))&1;const I=Array.from({length:es},(_,e)=>2*e),Q=[...I],vis=new Set(I);for(let i=0;i<Q.length;i++)for(let x=0;x<2;x++){let t=T(Q[i],x);if(!vis.has(t)){vis.add(t);Q.push(t);}}
const col=new Map(Q.map((s,i)=>[s,i]));let sig=Q.map(()=>0);function distinct(a){return new Set(a).size;}
function partition(a){const m=new Map;return a.map(v=>{if(!m.has(v))m.set(v,m.size);return m.get(v);});}
while(true){let s2=partition(Q.map(s=>[P(s),sig[col.get(T(s,0))],sig[col.get(T(s,1))]].join(',')));let n=distinct(s2);if(n===distinct(sig)){sig=s2;break;}sig=s2;}
const n=distinct(sig),S=Array.from({length:n},(_,i)=>i),rep=[];for(let i=0;i<Q.length;i++)rep[sig[i]]=Q[i];const trans=S.map(i=>[0,1].map(x=>sig[col.get(T(rep[i],x))])),O=S.map(i=>P(rep[i]));
// Acquire an exact semantic code from observed forecasts and their transition pullbacks.
let feats=[O],depths=[0],signature=partition(O),b=distinct(signature);for(let k=0;k<feats.length&&b<n;k++)for(let x=0;x<2&&b<n;x++){const u=trans.map(r=>feats[k][r[x]]),v=partition(signature.map((c,i)=>c+':'+u[i]));if(distinct(v)>b){feats.push(u);depths.push(depths[k]+1);b=distinct(v);signature=v;}}
if(b!==n)throw Error("nonseparating code");
function evaluate(fs){const dims=fs.map(f=>distinct(f));const targets=[];for(let x=0;x<2;x++)for(let i=0;i<fs.length;i++)targets.push({name:'x'+x+'/f'+i,v:trans.map(row=>fs[i][row[x]])});targets.push({name:'out',v:O});let totalRows=0,reads=0,fullRows=0,kernels=[];
for(let tar of targets){let differences=new Map;for(let s=0;s<n;s++)for(let t=0;t<s;t++)if(tar.v[s]!==tar.v[t]){const mask=fs.reduce((v,col,i)=>v|(col[s]!==col[t]?(1n<<BigInt(i)):0n),0n);if(mask===0n)throw Error("bad feature code");differences.set(mask,true);}
const size=b=>{let n=0;while(b){b&=b-1n;n++;}return n;};let clauses=[...differences.keys()].sort((a,b)=>size(a)-size(b));let minimal=[];for(let a of clauses)if(!minimal.some(b=>(a&b)===b))minimal.push(a);
let seen=new Set,best=null;function solve(mask,rows,count,cs){if(best&&(rows>best.rows||(rows===best.rows&&count>best.count)))return;if(cs.length===0){if(!best||rows<best.rows||(rows===best.rows&&count<best.count))best={mask,rows,count};return;}if(seen.has(mask))return;seen.add(mask);let c=cs[0];for(let i=0;i<fs.length;i++){let bit=1n<<BigInt(i);if(c&bit)solve(mask|bit,rows*dims[i],count+1,cs.filter(d=>(bit&d)===0n));}}
solve(0n,1,0,minimal);const ids=fs.map((_,i)=>i).filter(i=>best.mask&(1n<<BigInt(i)));const lut=Array(best.rows).fill(null);for(let s of S){let a=0;for(let i of ids)a=a*dims[i]+fs[i][s];if(lut[a]!==null&&lut[a]!==tar.v[s])throw Error("nonfunctional");lut[a]=tar.v[s];}kernels.push({ids,lut});reads+=best.count;totalRows+=best.rows;fullRows+=dims.reduce((a,b)=>a*b,1);}
let checks=0;for(let h of S){for(let x of [0,1]){let code=fs.map(f=>f[h]);function op(k){let v=0;for(let i of k.ids)v=v*dims[i]+code[i];return k.lut[v];}for(let i=0;i<fs.length;i++){if(op(kernels[x*fs.length+i])!==fs[i][trans[h][x]])throw Error("next code");checks++;}if(op(kernels.at(-1))!==O[h])throw Error("forecast");checks++;}}
function checkpoint(selected){
let bytes=[0x51,1,fs.length,2,2,selected.length&255,selected.length>>8,...dims];let width=d=>Math.ceil(Math.log2(d));
function pack(vals,ws){let a=0,b=0;for(let i=0;i<vals.length;i++){a|=vals[i]<<b;b+=ws[i];while(b>=8){bytes.push(a&255);a>>>=8;b-=8;}}if(b)bytes.push(a);}
for(let k=0;k<kernels.length;k++){let v=kernels[k],outdim=k===kernels.length-1?2:dims[k%fs.length];let repl=v.lut.map(x=>x??0),valid=v.lut.map((x,i)=>x===null?null:[i,x]).filter(Boolean),same=valid.every(j=>j[1]===valid[0][1]);if(same)bytes.push(0,valid[0][1]);else if(v.ids.length===1&&valid.every(([i,x])=>i===x))bytes.push(1,v.ids[0]);else if(v.ids.length===1&&dims[v.ids[0]]===2&&valid.every(([i,x])=>x===1-i))bytes.push(2,v.ids[0]);else{bytes.push(3,v.ids.length,...v.ids);pack(repl,repl.map(()=>width(outdim)));}}
let vals=[],ws=[];for(let e of selected){let q=sig[col.get(2*e)];for(let j=0;j<fs.length;j++){vals.push(fs[j][q]);ws.push(width(dims[j]));}}pack(vals,ws);
return Uint8Array.from(bytes);}
function replayEncoded(cps,selected){
let p=0;function rd(){return cps[p++];}if(rd()!==0x51||rd()!==1)throw Error("magic");const nf=rd(),nz=rd(),no=rd(),ec=rd()|(rd()<<8),D=Array.from({length:nf},rd),ks=[];if(ec!==selected.length)throw Error("init count");
function unpack(ws){let a=0,b=0;return ws.map(w=>{while(b<w){a|=rd()<<b;b+=8;}let x=a&((1<<w)-1);a>>>=w;b-=w;return x;});}
for(let k=0;k<nf*nz+1;k++){let code=rd(),d=k===nf*nz?no:D[k%nf];if(code<3){ks.push([code,rd()]);continue;}let ids=Array.from({length:rd()},rd),rows=ids.reduce((t,i)=>t*D[i],1);ks.push([code,ids,unpack(Array(rows).fill(Math.ceil(Math.log2(d))))]);}
let widths=[];for(let e of selected)for(let d of D)widths.push(Math.ceil(Math.log2(d)));let initials=unpack(widths);
if(p!==cps.length)throw Error("size");for(let i=0;i<selected.length;i++){let q=sig[col.get(2*selected[i])];for(let j=0;j<nf;j++)if(initials[i*nf+j]!==fs[j][q])throw Error("init");}
function run(k,prev){let [op,i,rows]=k;return op===0?i:op===1?prev[i]:op===2?1-prev[i]:rows[i.reduce((v,j)=>v*D[j]+prev[j],0)];}
for(let q of S){let prev=fs.map(f=>f[q]);for(let z=0;z<nz;z++){if(run(ks.at(-1),prev)!==O[q])throw Error("output");for(let j=0;j<nf;j++)if(run(ks[z*nf+j],prev)!==fs[j][trans[q][z]])throw Error("step");}}
return ks.reduce((c,k)=>(c[k[0]]++,c),[0,0,0,0]);}
const one=[0],every=Array.from({length:es},(_,i)=>i);let f0=checkpoint(one),fa=checkpoint(every);const types=replayEncoded(f0,one);replayEncoded(fa,every);

return {standaloneCheckpointBytes:f0.length,all256InitialSelectorCheckpointBytes:fa.length,opcodeCountsConstCopyNotGather:types,logicalPackedOutputTableBits:kernels.reduce((a,k,i)=>a+k.lut.length*Math.ceil(Math.log2(i===kernels.length-1?2:dims[i%fs.length])),0),fields:fs.length,stateBits:dims.reduce((a,v)=>a+Math.ceil(Math.log2(v)),0),kernelTables:targets.length,totalDenseLookupEntries:totalRows,totalStaticOperandReadsAcrossTables:reads,unprunedEntries:fullRows,certifiedAllStateOpChecks:checks,arityHistogram:kernels.reduce((h,k)=>(h[k.ids.length]=(h[k.ids.length]||0)+1,h),{})};}
let raw=[S];const bits=Array.from({length:Math.ceil(Math.log2(n))},(_,k)=>S.map(s=>s>>k&1));return {n,semanticProbeDepths:depths,semanticBasis:evaluate(feats),nativePackedIDBits:evaluate(bits),nativeScalarIDFallback:evaluate(raw)};}

console.log(JSON.stringify(synthesizeDemo(),null,2));
