# Exact tied edits in causal discrete computation

Scope: exact scoring and certified joint optimization steps on declared causal computation, not arbitrary globally optimal training or end-to-end language-model superiority. The following mechanisms extend the chain algorithm to arbitrary one-parent forests, nonlinear DAGs and genuine state-dependent indirect memory. Reuse established work; no priority claim. Three independent integer controls included and rerun; all passed.

## Theorem 1: all tied replacements in a forest
Fix a forest of N nodes for a teacher-forced batch. Every node v has zero or one parent p(v), external data and external parameter label k(v), chosen independently of any tested parameter edit. A root incoming state is given. For each parameter candidate a, each occurrence v has its own lookup f_v^a:S→S and cost c_v^a:S→R. A candidate means the same parameter setting at every occurrence but may induce different tables due to external data. Baseline tables f,c; total loss additive over nodes on their input; a local cost on output can be folded into the cost-on-input table separately for every candidate. Terminal losses can be attached as leaf readouts. No restriction on depth or fanout; no general joint readout across two changing siblings. R=Σ_v |A_{k(v)}| counts candidate-occurrence pairs.
Precompute W_v(z)=Σ_{u child v} V_u(z), V_v(x)=c_v(x)+W_v(f_v(x)) in reverse topological order. O(qN) entries and elementary additions for q=|S|. Let x'_v denote actual incoming state under the trial. Then
ΔL = Σ_{v edited} [ c'_v(x'_v)−c_v(x'_v)+W_v(f'_v(x'_v))−W_v(f_v(x'_v)) ].
Proof. Add and subtract V_v(x'_v) at every node in the edited computation. Each child input is its parent's edited output, so Σ_v W_v(f'_v(x'_v)) cancels the sum of all nonroot V terms, leaving baseline root values. At unchanged nodes the advantage is zero. Shared copied values cause no double subtraction: each node has one parent, yet every child loss belongs to a distinct subtree.
Depth-first traversal with a push/pop per label recovers nearest strict ancestor with same label as v. Marked descendants' inputs are obtained by applying unchanged path maps strictly between that ancestor and v to its altered output, or reading the precomputed baseline input if this is the first mark on the path. Process marked nodes of each key in topological order; score every alternative of one key without touching nodes of other keys.
For a bit, the four unary maps are identity, flip, set zero, set one. Precompute at each node inclusive parity P of the number of flip maps on the entire root path (simply ignore resets) and deepest reset z on that path; remember baseline inputs. For m nearest mark, j=parent(v), if depth(z_j)>depth(m) then new input at v equals its known baseline input: an unchanged reset erased m. Otherwise new input = edited output of m xor P_j xor P_m. Empty gap covered, and m's map is not counted twice. Thus O(N+R) elementary operations, O(N) baseline memory plus score/output and working workspace; if processing one key/candidate at a time no R-sized memo table is needed. Exact-real model for scoring; finite-precision or log probabilities require explicit error norm and tie policy. General q: compose path lookup functions by binary lifting in O(qN log N), and either evaluate O(log N) per candidate or materialize the gap function once O(q log N) per mark, followed by O(R). This is an upper bound only.
A preselected joint edit B, even to different keys and maps, has exactly the same identity on M=union of affected nodes. Sort marked vertices by DFS entry and use a nested-interval stack to find nearest ancestor in M. O(|M| log |M|) plus O(|M|) for bit state after baseline preprocessing; O(|M|) if the ordering is supplied. No claim that minimizing over all simultaneous assignments is similarly cheap. A monotone accepted descent terminates at a coordinatewise local minimum only if the finite search and revisit policy actually test every allowed coordinate; no global or speed claim.
Example implementation class: causal stack of external-address last-write cells; a write transforms ONE previously fetched state from any layer/slot, optionally an input-derived token. Several later writes can copy it, so memory depth and fanout are free of exponential joint state in the theorem. Routes fixed while editing relevant weights; true self-routing, joins of changed parents, or hidden dependent routing require another algorithm.
Boundary: source bit flips 0→1, duplicate to two inputs of XOR. Baseline and edited output are both zero, yet isolated branch effects at baseline sum to +2. Tree reverse additivity cannot be silently reused after a nonlinear reconvergence.
## Direct control
Ran deterministic integer-valued comparison of the formula with a forward replay for every (key,candidate): 1,600 forests; 124,472 nodes; 28,567 multiple-child nodes; 32,196 counterfactual queries; zero mismatches. Varying exogenous node tables, tied candidate choice, signed costs, multiple roots and mixed set/keep/flip; this is a code check, not an empirical speed or quality result. Exact oracle JS function body (seed is for repeatability only, not an algorithm threshold):
```js
let seed=251231; function r(n){seed=(Math.imul(seed,1664525)+1013904223)>>>0;return Math.floor(seed*n/2**32)}
function F(f,x){return f>>x&1}
let counts={forests:0,queries:0,nodes:0,copyforks:0,interaction:0};
for(let i=0;i<1600;i++){
 let N=2+r(150),K=1+r(1+Math.floor(Math.sqrt(N))),C=4;
 let p=[],d=[],P=[],z=[],keys=[],m=[],top=Array(K).fill(-1),children=Array.from({length:N},()=>[]),V=[],W=[],x=[],y=[],klist=Array.from({length:K},()=>[]),ff=[],cc=[],s0=[];
 for(let v=0;v<N;v++){
  p[v]=v===0||r(13)===0?-1:r(v);if(p[v]>=0)children[p[v]].push(v); d[v]=p[v]<0?0:d[p[v]]+1;keys[v]=r(K);klist[keys[v]].push(v);ff[v]=Array.from({length:C},()=>r(4)); cc[v]=Array.from({length:C},()=>[r(11)-5,r(11)-5]);s0[v]=r(2);
  let f=ff[v][0];P[v]=(p[v]<0?0:P[p[v]])^(f===1?1:0);z[v]=(f===0||f===3)?v:(p[v]<0?-1:z[p[v]]);
  x[v]=p[v]<0?s0[v]:y[p[v]]; y[v]=F(f,x[v]);
 }
 function dfs(v){let k=keys[v],old=top[k];m[v]=old;top[k]=v;for(let u of children[v])dfs(u);top[k]=old}
 for(let v=0;v<N;v++)if(p[v]<0)dfs(v);
 for(let v=N-1;v>=0;v--){W[v]=[0,0];for(let u of children[v])for(let b=0;b<=1;b++)W[v][b]+=V[u][b];V[v]=[0,1].map(b=>cc[v][0][b]+W[v][F(ff[v][0],b)]);}
 let base=x.reduce((s,b,v)=>s+cc[v][0][b],0);
 for(let k=0;k<K;k++)for(let a=0;a<C;a++){
  let delta=0,yy=[],naive=0;
  for(let v of klist[k]){let u=m[v],b=x[v],j=p[v];if(u>=0){
     let reset=z[j];if(reset>=0&&d[reset]>d[u])b=x[v];else b=yy[u]^P[j]^P[u];}
    yy[v]=F(ff[v][a],b);delta+=cc[v][a][b]-cc[v][0][b]+W[v][yy[v]]-W[v][F(ff[v][0],b)];
  }
  let Y=[];for(let v=0;v<N;v++){let b=p[v]<0?s0[v]:Y[p[v]],w=keys[v]===k?a:0;naive+=cc[v][w][b];Y[v]=F(ff[v][w],b);}
  if(delta!==naive-base)throw Error("delta");counts.queries++;
 }
 counts.forests++;counts.nodes+=N;counts.copyforks+=children.filter(c=>c.length>=2).length;
}
console.log(counts)
```
## Prior, not priority
The preceding [tied.md](../tied.md) proves chain telescoping and the bit-gap method; this forestrial combination is a generalization, not a new coordinate-descent family. Kschischang, Frey, Loeliger, Factor Graphs and the Sum-Product Algorithm (https://people.csail.mit.edu/jrennie/papers/other/kschischang-sumproduct-01.pdf), is prior for exact one-variable messages on acyclic factor graphs; Alon–Schieber (https://arxiv.org/abs/2406.06321) for semigroup products on paths. No priority claim for either known primitives or their combinations. Nonlinear reconvergence and Boolean differences prior: https://doi.org/10.1016/0045-7906(82)90012-X; pseudo-Boolean multilinear representation: https://www.sciencedirect.com/science/article/pii/S0166218X12001102. Use primary sources.
## General multi-input and endogenous routing comparator
First comparator: exact simultaneous deductive variation replay. At each bit DAG node v hold S_v={trial j: bit differs from baseline}. Given sorted sets for parents and trial indices changing v's local function, merge their union, evaluate the actual candidate table in each surviving lane, retain differences, accumulate actual loss deltas. Unaffected trials need no evaluation. For bounded fanin deterministic merge O(N+R+Σ_{u→v}|S_u|), worst O(NK), plus storing frontiers/scores; wide bitset as floor-competitive comparator if measured. Equivalent mechanism to classic deductive fault simulation, not invention. Joint changes are single lane, not additive single-edit shortcut. Next specifically test deep indirect reads/writes whose locations change under intervention: sparse exceptional-register states per candidate over a shared baseline, exact conditional updates; compare full cost including transport and table reclamation. No claim before control.
## Theorem 2: exact multi-scenario edits with endogenous indirect reads/writes
Chosen because fixing routes is a real expressivity restriction, unlike changing one more constant. Competing methods are replay of every alternative, general per-gate deductive fault simulation, and general variational execution. We expected sparse counterfactual states to make divergent routing tractable without union-of-all-addresses expansion. Dense divergence or frequent large fanout changes the choice; measured costs and memory determine fallback, with no arbitrary probability. This is a specialized instance of established concepts, not priority for variational execution.
Assume a deterministic synchronous instruction trace (operations and number of steps fixed, address and content fully dynamic), with initial identical banks, E slots, J trial IDs. At each scalar represent baseline plus exceptions j→value, where value differs. An operation of bounded arity on scalar parents checks the union of their exceptions and the scenarios overriding the op; no other scenario can differ in output. Conditional gates, multiple nonlinear parents and tied edits across arbitrary steps are valid, provided branch control is represented as a value rather than changing the shared instruction sequence. Trials may be preselected simultaneous joint edits.
Each memory slot a stores baseline m[a] and its own map E_a of trial exceptions.
* Read address vector with baseline b and D={j:p_j≠b}: for j∉D read E_b[j] else m[b]; for j∈D read the alternative m[p_j] with E_{p_j}[j] override. Construct output by enumerating E_b excluding D and all of D, keeping only values different from m[b]. No enumeration over unaffected scenarios or over all addresses, aside from initializing storage.
* Write with baseline address b, payload w and exception lists D={j:p_j≠b}, P={j:v_j≠w}. For the new nominal slot, construct E'_b from payload exceptions in P minus D, and for every j in D keep OLD M_j[b] if it differs from the NEW baseline w. For j in D also overwrite alternate cell p_j's exception for j with v_j or delete it if equal to that cell's baseline. Set m[b]=w and replace E_b by E'_b. Applies to overwrite semantics; a gated or read-modify-write operation must either decompose to explicit reads and computed payload or use a dedicated proof. Proof is partition of (slot,trial) into four cases a=b/p_j=b. Induction gives exact bank, output and local losses for all trials.
* Complexity with unit-cost scalar functions, direct array of slot roots, and balanced per-exception maps: O(E+J + (T + R + Σ_g Σ_{u→g}|S_u| + Σ_reads(|D|+|E_b|) + Σ_writes(|D|+|P|) + Σ_outputs |S|) log(J+2)) amortized; E+J outside log suffices for initialization, T counts fixed primitives and R incident edits on the trace. If O(d/gate) lookup cost for d-bit vector/local decode attach actual cost, plus loss addition, memory traffic, heap allocation, data preparation and post-acceptance reuse/invalidation. Disposal of overwritten E_b maps charged to prior inserted nodes when using a non-shared implementation. No claim that this dominates bit-parallel dense execution. Space O(E+L+J+peak actual exceptions across live cells/scalars+scratch), worst O((E+L)(J+1)+J) including temporary maps of bounded-arity operations, where L is the maximum number of simultaneously live scalar values excluding the bank; O(EJ) only when L=O(E), E,J≥1. Count checkpoint/program and exceptional edit tables separately. Read/write attribute vectors must be immutable through the primitive and separately owned. Program counter must remain fixed or predicated; precision, stochastic seeds and overflow must be specified. Given fixed batch/dropout etc., the ranking is exact for that batch, not proof of held-out improvement.
Reference validation: 400 coupled automata with state-dependent reads AND writes, joint changes to address and payload on 112,844 scenario-steps, 17,007 reads and 17,007 writes, 260,743 trial-steps. All post-step registers, hidden output and cumulative squared-error losses equal independent full reexecution. No assertion that random workload is representative or that it sped up. Source checker:
```js
let seed=21361231;const rand=(n)=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return Math.floor(seed*n/4294967296)};
let nTrials=0,nReads=0,nWrites=0,nVal=0,nRoute=0,nDual=0,nResets=0;
function pack(x,e=new Map){return {x,e}}
function at(v,j){return v.e.has(j)?v.e.get(j):v.x}
function op(f,vs,ed=new Map){let x=f(vs.map(v=>v.x),0),e=new Map,ids=new Set(ed.keys());for(let v of vs)for(let j of v.e.keys())ids.add(j);for(let j of ids){let y=f(vs.map(v=>at(v,j)),ed.get(j)||0);if(x!==y)e.set(j,y)}return pack(x,e)}
for(let run=0;run<400;run++){
 const L=2+rand(9),K=1+rand(30),T=10+rand(65);let m=Array.from({length:L},()=>pack(rand(L))),M=Array.from({length:K+1},()=>m.map(v=>v.x));
 let state=pack(rand(L)),s=M.map(()=>state.x),loss=Array(K).fill(0),raw=Array(K+1).fill(0);
 function read(p){let b=p.x,r=m[b],e=new Map;for(let [j,y] of r.e)if(!p.e.has(j))e.set(j,y);for(let [j,c] of p.e){let y=at(m[c],j);if(y!==r.x)e.set(j,y)}return pack(r.x,e)}
 function wr(p,v){let b=p.x,x=v.x,old=m[b],next=new Map;for(let [j,y] of v.e)if(!p.e.has(j))next.set(j,y);for(let [j,c] of p.e){let y=at(old,j);if(y!==x)next.set(j,y);let u=at(v,j);if(u!==m[c].x)m[c].e.set(j,u);else m[c].e.delete(j)}m[b]=pack(x,next);nResets+=old.e.size}
 for(let t=0;t<T;t++){
  let g=Array.from({length:6},()=>rand(L)),edit=new Map;for(let i=0,l=rand(5);i<l;i++)edit.set(rand(K),1+rand(2));
  function rf([z],a){return (g[0]*z+g[1]+a*g[2])%L}function wf([z,y],a){return (g[2]*z+g[3]*y+g[4]+a)%L}function vf([z,y],a){return ((z^y^g[1])+a*g[5])%L}function sf([v,y],a){return (g[4]*v+y+g[5]+a)%L}
  let p=op(rf,[state],edit),y=read(p),b=op(wf,[state,y],edit),v=op(vf,[state,y],edit),ns=op(sf,[v,y],edit);wr(b,v);
  for(let [j,z] of ns.e)loss[j]+=(z-g[0])**2-(ns.x-g[0])**2;
  for(let j=-1;j<K;j++){
   let id=j+1,a=edit.get(j)||0,pr=rf([s[id]],a),yr=M[id][pr],br=wf([s[id],yr],a),vr=vf([s[id],yr],a);
   M[id][br]=vr;s[id]=sf([vr,yr],a);raw[id]+=(s[id]-g[0])**2;
   if(j>=0&&(s[id]!==at(ns,j)||loss[j]!==raw[id]-raw[0]))throw Error('hidden/loss');for(let i=0;i<L;i++)if((j<0?m[i].x:at(m[i],j))!==M[id][i])throw Error('cell');
  }
  nVal+=v.e.size;nRoute+=b.e.size;nDual+=[...b.e.keys()].filter(j=>v.e.has(j)).length;state=ns;nReads++;nWrites++;nTrials+=K;
 }
}
console.log({programs:400,nTrials,nReads,nWrites,nVal,nRoute,nDual,nResets});
```
Nearest antecedents: Armstrong, A Deductive Method for Simulating Faults in Logic Circuits (https://doi.org/10.1109/T-C.1972.223542); Meinicke et al., VarexJ variability-aware interpreter, including conditional heap fields and references (https://wwwiti.cs.uni-magdeburg.de/iti_db/publikationen/ps/auto/M14.pdf); Wang et al., Faster Mutation Analysis via Equivalence Modulo States (https://arxiv.org/abs/1702.06689). Distinction is explicit sparse per-slot, per-edit accounting and direct comparator for exact discrete language training, not a claim of novel generic parallel execution. Subsequent highest-leverage experiment: dictionary-based sparse versus bit-parallel and direct replay on a frozen teacher-forced language trace with a learned hidden address; no token accuracy or compute-gain claim until held-out tasks and end-to-end costs.

## Theorem 3: certified simultaneous edits in DAGs and indirect memory
Motivation: rebuilding every score after each accepted coordinate can cost more than a forward pass. We want simultaneous improvements with an exact mathematical certificate, not guessed independence. Alternative is direct replay of the proposed joint batch. Choose certificate only if checking/reusing it or choosing a large compatible batch pays for its own incidence scans, including alternate-address joins. It suffices to keep any compatible subset; never claim an efficiently obtained maximum independent set or automatic speedup.
Let J candidate edits be to distinct coordinates or require assignments to a shared key be compatible (we simply forbid two on one coordinate). During exact single-edit execution, S_u is the set of candidates for which scalar u differs from baseline; M_g is the set of candidates that directly change gate g. At every fixed scalar gate g and each output loss define I_g=M_g∪⋃_{u input g}S_u. The collection of capacity-one constraints |B∩I_g|≤1 certifies any batch B. Induction: every operand and the rule used at g match those for the unique affected trial in B (or baseline), and all other selected trials yield baseline at g. At each output this gives exact additivity ΔL(B)=Σ_{j∈B}ΔL(j). High fanout is allowed; incompatible incidences do not imply actual synergy. Do not confuse the capacity test with an iff. Hyperedges enable a certificate without materializing all individual pair edges in a clique.
Dynamic register extension. Invariant: each scalar and bank cell either equals baseline under every selected singleton and the batch, or has one selected singleton differing and the batch equals it. Write E_a for singleton deviations from current baseline at slot a; D for singleton changes to the address (nominal b); P for payload changes. At a read impose |B∩(D∪E_b)|≤1. For each chosen i∈D require B∩E_{p_i}⊆{i}. If no route changes, unique-owner property at b propagates. If exactly i changes route, the alternate cell has no other owner, the true read equals solo i, and others see baseline b. At a write impose |B∩(D∪P)|≤1. For each chosen i∈D require B∩(E_b∪E_{p_i})⊆{i} **before** modifying the bank. If no route changes, new b is exactly unique-owner payload, every other cell retains its owner. If i diverts the write, old b after skipped write equals solo i, because no other selected trial changed its old contents; other selected singletons overwrite b with baseline payload. At the alternate location p_i only i writes, and no other prior deviation survives among the selected solos; all other cells retain the induction invariant. Applies to single memory primitive, computed address/payload immutable through update, fixed instruction skeleton. If multiple reads/writes or simultaneous read-modify-write operations, expand faithfully in execution order; no concurrent-write promise. There is no requirement of distinct training examples, only these within-trace compatibility conditions. Can test membership for a preselected batch with stored counts of B∩E_a (plus own membership) or scan participating sets; building all compatibility constraints can be expensive (naively Σ_{i∈D}(|E_b|+|E_{p_i}|)). In dense cases do one ordinary replay instead. Correctness of a certified block does not imply eventual global convergence.
Minimal alias counterexample: baseline cells b=d=0, an earlier edit changes d=1 but not b, later independent edit reads d instead of b. Both singletons return 0, both jointly return 1. Skipped-write twin: an earlier edit changes b=1, later baseline overwrite b=0 is diverted to d by a second edit. Each singleton ends with b=0, the batch ends with b=1. Looking only at nominal reads/writes or address changes misses these.
Integer direct controls: 1,500 generated programs, 29,103 subsets of size at least two evaluated against independent complete joint and singleton executions. 6,633 satisfy the certificate, including 3,206 nonzero predicted additive losses. Zero loss/final per-cell unique-owner discrepancies in the certified subset; drop only the alternative/skipped alias checks while retaining capacity constraints and 539 newly admitted subsets violate joint loss or final state representation. Enumeration is a test only. Code:
```js
let seed=11712; const r=n=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return Math.floor(seed*n/2**32)};let pass=0,den=0,programs=0,nontrivial=0,mismatch=0,basePass=0,unsafe=0;
for(let run=0;run<1500;run++){
 let K=2+r(5),D=2+r(6),T=2+r(7),J=2**K;let init=Array.from({length:D},(_,i)=>i),M=Array.from({length:J},()=>init.slice()),S=Array(J).fill(r(D)),loss=Array(J).fill(0),ok=Array(J).fill(true),lax=ok.slice();
 function singleIndex(k){return 1<<k}
 function bits(v){let m=0;for(let k=0;k<K;k++)if(v[singleIndex(k)]!==v[0])m|=1<<k;return m}
 function cap(m){for(let z=1;z<J;z++)if(((z&m)&((z&m)-1))!==0){ok[z]=false;lax[z]=false}}
 function ban(j,c){for(let z=1;z<J;z++)if((z&(1<<j))&&(z&c&~(1<<j)))ok[z]=false}
 let tok=0;
 function stepFun(parents,key,F){let s=parents.reduce((a,p)=>a|bits(p),key>=0?1<<key:0);cap(s);return Array.from({length:J},(_,z)=>F(parents.map(p=>p[z]),key>=0&&Boolean(z&(1<<key))))}
 for(let t=0;t<T;t++){tok=r(D);let a=r(D),b=r(D),c=r(D),k0=r(K+1)-1,k1=r(K+1)-1,k2=r(K+1)-1;
  let p=stepFun([S],k0,([s],e)=>e?(a+s)%D:tok), dm=bits(p),ev=(a)=>bits(M.map(m=>m[a]));cap(dm|ev(p[0]));for(let j=0;j<K;j++)if(dm&(1<<j))ban(j,ev(p[1<<j]));
  let Y=M.map((m,z)=>m[p[z]]);let w=stepFun([S,Y],k1,([s,y],e)=>e?(a+s+y)%D:b),v=stepFun([Y],k2,([y],e)=>e?(c+y+1)%D:c),dw=bits(w),pv=bits(v);
  cap(dw|pv);for(let j=0;j<K;j++)if(dw&(1<<j))ban(j,ev(w[0])|ev(w[1<<j]));
  for(let z=0;z<J;z++){M[z][w[z]]=v[z];loss[z]+=(Y[z]-tok)**2}
  S=Y;
 }
 programs++;
 for(let z=0;z<J;z++){let gs=0,n=0,ind=[];for(let k=0;k<K;k++)if(z&(1<<k)){n++;ind.push(1<<k);gs+=loss[1<<k]-loss[0]}
 if(n<2)continue;den++;let tr=gs===loss[z]-loss[0];for(let j=0;j<D;j++){let own=ind.filter(q=>M[q][j]!==M[0][j]);if(own.length>1||M[z][j]!==M[own[0]||0][j])tr=false}
 if(ok[z]){pass++;if(gs!==0)nontrivial++;if(!tr)mismatch++}if(lax[z]&&!ok[z]&&!tr)unsafe++;}
}console.log({programs,all:den,certificates:pass,withNonzeroLoss:nontrivial,mismatch,unsafeIfIgnoreAlias:unsafe});
```

