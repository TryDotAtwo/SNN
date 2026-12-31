"""Exact remaining-cap repair in the actual selected CTP topology.
Independent omitted one-level KT child/BOS leaf overrides; no probability
refit, no raw replay, no support changes outside disclosed finite menu."""
from ctw_expand_driver import *
from ctw_mdl import ModelNode,reduce_counts,compressed_children,edgecost,nodecost,termcost,uv
from functools import cmp_to_key
from collections import Counter

def difference(a,b,fee):
 # a/b probability ratio, its negative log may be negative.
 assert not a.children and not b.children
 return Score(a.lo-b.hi,a.hi-b.lo,fee,a.terms+tuple((n,-e)for n,e in b.terms))
def scan(A,M,S,B=None):
 Q=[(j,z,True)for j,z in zip(A.roots,M.roots)];rows=[];opts=[];log=Counter();N=0
 def score(C,P):
  nonlocal N
  N+=sum(C)
  if sum(C):rows.append(S.local(C,P))
 def candidate(z,key,C,P,fee):
  if B is None or fee>B:return
  q=difference(S.local(C,P),S.local(C,z.counts),fee)
  if S.compare(q,S.zero)>0:opts.append((q,id(z),key,P))
 while Q:
  j,z,eligible=Q.pop();log["nodes"]+=1;c=A.counts(j)
  if reduce_counts(c)!=z.counts:raise ValueError("selected node count/odds")
  T=A.term(j);D={b:(k,L,x)for b,k,L,x in compressed_children(A,j)}
  H={b:(key,L,v)for b,key,L,v in z.children}
  if z.term is not None:
   if reduce_counts(T)!=z.term or not sum(T):raise ValueError("terminal odds")
   score(T,z.term)
  else:
   score(T,z.counts)
   if eligible and sum(T):
    p=reduce_counts(T);candidate(z,2,T,p,termcost(p))
  for b,(k,L,x)in D.items():
   C=A.counts(k)
   if b in H:
    key,n,v=H[b]
    if n!=L and not(n==1 and not v.children and v.term is None):raise ValueError("selected edge length")
    if A.tape is not None:
     if A.label(j,k,b,n)!=(key,n):raise ValueError("selected edge label")
    elif (x&((1<<n)-1))!=key:raise ValueError("selected rolling edge label")
    Q.append((k,v,n==L))
   else:
    score(C,z.counts)
    if eligible:
     p=reduce_counts(C);candidate(z,b,C,p,edgecost(1)+nodecost(p))
  if set(H)-set(D):raise ValueError("selected child absent in arena")
  if not eligible:log["short_leaf_excluded"]+=1
 assert N==sum(sum(A.counts(j))for j in A.roots)
 return S.combine(tuple(rows),len(M.wire)),opts,dict(log)
def repair(opts,S,B):
 # Same-cost items independent: at most floor(B/c) selected. Retain
 # exact largest gains per cost, then exact 0/1 knapsack.
 by={}
 for q,*v in opts:by.setdefault(q.byte,[]).append((q,*v))
 L=[]
 for c,v in sorted(by.items()):L.extend(sorted(v,key=cmp_to_key(lambda a,b:-S.compare(a[0],b[0])))[:B//c])
 R=[None]*(B+1);R[0]=(S.zero,())
 for a in L:
  q=a[0]
  for c in range(B,q.byte-1,-1):
   x=R[c-q.byte]
   if x is None:continue
   z=S.combine((x[0],q))
   if R[c] is None or S.compare(z,R[c][0])>0:R[c]=z,x[1]+(a,)
 best=max((x for x in R if x is not None),key=cmp_to_key(lambda a,b:S.compare(a[0],b[0])))
 return best,dict(all_positive=len(opts),retained=len(L),cost_classes=len(by))
def pack_edit(M,L):
 E={}
 for q,i,k,p in L:
  if k in E.setdefault(i,{}):raise AssertionError("duplicate edit")
  E[i][k]=p
 out=bytearray(b"CTP1");Q=[("node",z)for z in reversed(M.roots)]
 while Q:
  mode,z=Q.pop()
  if mode=="edge":
   b,key,n,v=z;out+=uv(n)+(key>>1).to_bytes((n-1+7)//8,"little");Q.append(("node",v));continue
  R=E.get(id(z),{});term=R.get(2,z.term);C=list(z.children)
  for b in (0,1):
   if b in R:C.append((b,b,1,ModelNode(R[b],None,())))
  C.sort(key=lambda x:x[0]);p=z.counts;out.append((4 if term is not None else 0)|sum(1<<b for b,k,n,v in C));out+=uv(p[0])+uv(p[1])
  if term is not None:out+=uv(term[0])+uv(term[1])
  for e in reversed(C):Q.append(("edge",e))
 return bytes(out)
def run_repair(old,base,out):
 start=perf_counter();meta=json.loads(Path(old+".json").read_text());bm=json.loads(Path(base+".json").read_text());B=meta["cap_bytes"]-meta["actual_bytes"]
 cap=next(int(x.split()[1])*1024 for x in Path("/proc/meminfo").read_text().splitlines()if x.startswith("MemAvailable:"))//2
 if cap<bm["training_cache_bytes"]:raise ValueError("shared resource cap")
 w=Path(old+".bin").read_bytes()
 if hashlib.sha256(w).hexdigest()!=meta["checkpoint_sha256"] or len(w)!=meta["actual_bytes"]:raise ValueError("frozen expanded hash")
 t=perf_counter();A,D=read_arena(bm["training_cache"]);load_s=perf_counter()-t;S=ScaledScorer(bm["raw_bits"],0);M=Model(w)
 t=perf_counter();q,opts,R=scan(A,M,S,B)
 # Match prior scalar frozen score interval (exact factor reconstitution).
 upper=F(meta["raw_upper"]);lowers=[F(p["raw_lower"])for p in meta["passes"]if p["bytes"]==len(w)and F(p["raw_upper"])==upper]
 if not lowers and meta["checkpoint_sha256"]==bm["checkpoint_sha256"]:
  lowers=[F(bm["fit_ledger"]["loss_lower_ticks"],1<<bm["fit_ledger"]["tick_bits"])]
 if not lowers or max(F(q.lo,S.Q),min(lowers))>min(F(q.hi,S.Q),upper):raise ValueError("expanded score contradiction")
 (d,chosen),P=repair(opts,S,B);v=pack_edit(M,chosen);assert len(v)==len(w)+d.byte<=meta["cap_bytes"]
 rr,_,R1=scan(A,Model(v),S);expect=Counter(bag(q));expect.update(bag(d));assert bag(rr)=={n:e for n,e in expect.items()if e}
 assert rr.byte==len(v)
 lower=F(meta["raw_lower"]);U=F(rr.hi,S.Q);L=F(rr.lo,S.Q);bl,bh=(F(bm["fit_ledger"][k],1<<bm["fit_ledger"]["tick_bits"])for k in ("loss_lower_ticks","loss_upper_ticks"))
 with open(out+".bin","xb")as f:f.write(v)
 R=dict(scope="authorized same saved FIT arena only; exact independent immediate-leaf/BOS residual cap repair, not general hard-cap optimum",base_sha256=bm["checkpoint_sha256"],before_sha256=meta["checkpoint_sha256"],fit_sha256=bm["fit_sha256"],fit_bytes=bm["fit_bytes"],actual_bytes=len(v),cap_bytes=meta["cap_bytes"],checkpoint=out+".bin",checkpoint_sha256=hashlib.sha256(v).hexdigest(),old_bytes=len(w),added_bytes=d.byte,chosen=len(chosen),options=P,scan=R,verify_scan=R1,exact_arena_factor_delta=True,raw_lower=str(lower),raw_upper=str(U),gap=str(max(F(0),U-lower)),raw_loss_bits_interval=[float(L),float(U)],paid_loss_bits_interval=[float(L+8*len(v)),float(U+8*len(v))],raw_gain_vs_base_interval=[float(bl-U),float(bh-L)],paid_gain_vs_base_interval=[float(bl-U+8*(bm["checkpoint_bytes"]-len(v))),float(bh-L+8*(bm["checkpoint_bytes"]-len(v)))],raw_repair_gain_interval=[float(-F(d.hi,S.Q)),float(-F(d.lo,S.Q))],hard_cap_optimum_certified=False,resource_cap=cap,times=dict(arena_load=load_s,repair_and_verify=perf_counter()-t,total=perf_counter()-start,prior_expansion=meta["times"]["total"]),peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 with open(out+".json","x")as f:json.dump(R,f,sort_keys=True)
 return R
if __name__=="__main__":
 print(json.dumps(run_repair("pg1184_ctp_expand299","pg1184_ctp","pg1184_ctp_expand299_final")),flush=True)

