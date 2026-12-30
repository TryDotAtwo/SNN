
/* Finite decision reference: integer costs in ONE declared unit.
   Cohort-specific route cost already includes setup/migration/consumer verification.
   Peak resources are separate hard limits, never mixed into an invented score.
   Proof of backend semantics, measured time bounds, and live telemetry aren't supplied by this checker. */
const B=x=>BigInt(x);
function peak(lives){
 let out={},by={};for(const [res,a,b,n] of lives){if(a>=b||n<0)throw Error('bad half-open lifetime');(by[res]??=[]).push([a,B(n)],[b,-B(n)]);}
 for(const [r,events] of Object.entries(by)){let live=0n,m=0n;
   const d=new Map();for(const [t,z] of events)d.set(t,(d.get(t)||0n)+z);
   for(const [_,z] of [...d].sort(([a],[b])=>a-b)){live+=z;m=live>m?live:m;}
   out[r]=m;
 }return out;
}
const fits=(record,limits,contract)=>{
 if(!record||record.contract!==contract||!record.completed||record.time==null||!record.verified)return false;
 if(limits.time!=null&&B(record.time)>B(limits.time))return false;
 if(record.needsReplay&&!record.canReplay)return false;
 return Object.entries(peak(record.live||[])).every(([k,v])=>limits[k]==null||v<=B(limits[k]));
};
function dominates(a,b){return a.every((z,i)=>z<=b[i])&&a.some((z,i)=>z<b[i]);}
function minExpected(plans,mass){
 if(!mass||mass.some(x=>B(x)<0n)||!mass.some(x=>B(x)>0n))throw Error('missing prior');
 const score=p=>p.times.reduce((s,z,i)=>s+B(mass[i])*z,0n);
 const v=plans.map(score);const best=v.reduce((a,b)=>a<b?a:b);
 return plans.filter((p,i)=>v[i]===best);
}
function policies(worlds,limits,contract){
 const out=[];const add=(tag,rows)=>{
  if(rows.every(r=>fits(r,limits,contract)))out.push({tag,times:rows.map(r=>B(r.time))});
 };
 const common=(xss)=>xss.length?xss[0].filter(v=>xss.every(x=>x.includes(v))):[];
 for(const a of common(worlds.map(w=>Object.keys(w.direct))))add(a,worlds.map(w=>w.direct[a]));
 for(const p of common(worlds.map(w=>Object.keys(w.probes)))){
  const groups=new Map();worlds.forEach((w,i)=>{const o=w.probes[p].outcome;if(!groups.has(o))groups.set(o,[]);groups.get(o).push(i);});
  const entries=[...groups];const pick={};function visit(i){
   if(i===entries.length){
    const rows=worlds.map(w=>{const t=w.probes[p];const c=t.remaining[pick[t.outcome]];
     if(!c||t.cost==null||c.time==null)return null;
     // Common absolute timeline for both lifetimes (may overlap after handoff).
     return {...c,live:[...(t.live||[]),...(c.live||[])],time:B(t.cost)+B(c.time)};
    });
    add(p+' '+JSON.stringify(pick),rows);return;
   }
   const [o,ids]=entries[i];for(const a of common(ids.map(k=>Object.keys(worlds[k].probes[p].remaining)))){
    pick[o]=a;visit(i+1);
   }
  }visit(0);
 }
 return out;
}
function frontier(plans){return plans.filter((p,i)=>!plans.some((q,j)=>i!==j&&dominates(q.times,p.times)));}
function verifySelector(){
 // Logical fixture only; none of these are production priors, per-device costs or caps.
 const ok=(time,m=1,more={})=>({contract:'verified-update',completed:true,verified:true,time,live:[['vram',2,4,m]],...more});
 const worlds=['a','b','c'].map((v,i)=>({
  direct:{dense:ok(10),sparse:ok([4,16,9][i]),'uncertified-screen':ok(1,0,{completed:false}),'wrong-loss':ok(1,0,{contract:'other'})},
  probes:{prefix:{outcome:i===0?'seen':'ambiguous',cost:2,live:[['vram',0,3,2]],
  remaining:{dense:ok([8,8,8][i],2),sparse:ok([2,14,6][i],2),partial:ok(1,2,{needsReplay:true,canReplay:i===0})}}}
 }));
 const P=policies(worlds,{time:20,vram:4},'verified-update');
 const best=minExpected(P,[1,1,1]);
 if(best.some(x=>x.tag.includes('uncertified')||x.tag.includes('wrong-loss')))throw Error('semantic guard');
 const key=best.map(x=>x.times.join(',')).join(';');
 if(!key.includes('3,10,10'))throw Error('contingent-cost: '+key);
 // World b,c show same observation: no policy may secretly choose sparse only on c.
 if(P.some(x=>x.times.join(',')==='3,10,8'))throw Error('clairvoyance');
 // If prefix and continuation peaks overlap, price each live byte.
 let tight=policies(worlds,{time:20,vram:3},'verified-update');
 if(tight.some(x=>x.tag.startsWith('prefix')))throw Error('overlapping capacity failure');
 // A phase ending at the same instant another begins is released; not double counted.
 if(peak([['host',0,2,2],['host',2,3,3]]).host!==3n)throw Error('endpoint');
 // Hard obligations apply even to a scenario with zero empirical mass.
 let limit=policies(worlds,{time:11,vram:4},'verified-update');
 if(limit.some(x=>x.tag==='sparse'))throw Error('hard support');
 const f=frontier(P);
 if(f.some(x=>P.some(y=>dominates(y.times,x.times))))throw Error('frontier');
 return {legalPolicies:P.length,nondominated:f.length,expectedCostChoice:key,overlapRestricted:tight.map(x=>x.tag),currentClaim:'fixture-only'};
}

console.log(verifySelector());
