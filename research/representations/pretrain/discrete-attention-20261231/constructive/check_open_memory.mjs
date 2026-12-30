function auditOpenMemory(){
const E=[];for(let schema=0;schema<4;schema++)for(let r=0;r<2;r++)for(let s=0;s<2;s++)E.push({schema,r,s});
const norm=(h,schema)=>h.map(([u,r,v])=>((schema>>r)&1)?[v,r,u]:[u,r,v]);
function slow(h,e,q){let seen=[],y=q,rs=norm(h,e.schema);for(let r of [e.r,e.s]){let j=rs.length-1;for(;j>=0;j--)if(rs[j][0]===y&&rs[j][1]===r)break;if(j<0)return [null,seen];seen.push(j);y=rs[j][2];}return [y,seen];}
function check(w,d){if(!w)throw Error(d);}
function renamed(h){return h.map(([u,r,v])=>[101+3*u,r,101+3*v]);}
const Sig=e=>[e.r,e.schema>>e.r&1,e.s,e.schema>>e.s&1].join('');
const types=new Map(E.map(e=>[Sig(e),e]));let canonical=0;
for(let teacher of types.values()){let h=[[0,teacher.r,1],[1,teacher.s,2]].map(([u,r,v])=>teacher.schema>>r&1?[v,r,u]:[u,r,v]);for(let e of E){let a=slow(h,e,0)[0];check((a===2)===(Sig(e)===Sig(teacher)),'characteristic');canonical++;}}
let seed=725605;function rnd(n){seed=(Math.imul(1664525,seed)+1013904223)>>>0;return Math.floor(seed*n/4294967296);}
let prefixes=0,lookups=0,paths=0,supportComparisons=0,unions=0,maxSupport=0,changedSchema=0,renames=0;
for(let a=0;a<200;a++){
 const atoms=2+rnd(16),T=5+rnd(35),h=[],scores=Array(E.length).fill(0),matched=Array(E.length).fill(0),Ms=Array.from({length:4},()=>new Map()),offset=Array(4).fill(0);
 for(let t=0;t<T;t++){let fact=[rnd(atoms),rnd(2),rnd(atoms)];h.push(fact);for(let s=0;s<4;s++){let [u,r,v]=norm([fact],s)[0],M=Ms[s];if(!M.has(u))M.set(u,new Map);M.get(u).set(r,v);}let q=rnd(atoms),target=rnd(atoms+1)-1;if(target===-1)target=null;
 let answers=E.map((e,i)=>{let p=slow(h,e,q);scores[i]+=+(p[0]!==target);return p;});
 for(let s=0;s<4;s++){let M=Ms[s],miss=+(null!==target);offset[s]+=miss;for(let [r,v] of M.get(q)||[]){lookups++;for(let [s2,w] of M.get(v)||[]){let i=s*4+r*2+s2;matched[i]+=+(w!==target)-miss;paths++;}}}
 for(let i=0;i<E.length;i++){let a=answers[i],retain=new Set(a[1]),g=h.filter((_,j)=>retain.has(j)||rnd(2)===0);check(slow(g,E[i],q)[0]===a[0],"unstable positive support");supportComparisons++;
 let renamedOut=slow(renamed(h),E[i],101+3*q)[0];check(renamedOut===(a[0]===null?null:101+3*a[0]),"equivariance");renames++;
 for(let j=0;j<i;j++)if(a[0]!==answers[j][0]){let keep=new Set([...a[1],...answers[j][1]]),w=h.filter((_,k)=>keep.has(k));check(w.length<=4&&slow(w,E[i],q)[0]===a[0]&&slow(w,E[j],q)[0]===answers[j][0],"small witness");unions++;maxSupport=Math.max(maxSupport,keep.size);if(E[i].schema!==E[j].schema)changedSchema++;}}
 prefixes++;}
 for(let i=0;i<E.length;i++)check(scores[i]===matched[i]+offset[E[i].schema],"causal sparse loss");
}
return {rawPrograms:E.length,distinctPrograms:types.size,characteristicPairs:canonical,streams:200,queries:prefixes,positiveFirstHopEnumerations:lookups,completedPaths:paths,scoreComponents:3200,singleProgramSupportChecks:supportComparisons,renamingChecks:renames,distinguishingUnions:unions,distinguishingDifferentWriteSchemas:changedSchema,maxRetainedEvents:maxSupport};}

console.log(JSON.stringify(auditOpenMemory(),null,2));
