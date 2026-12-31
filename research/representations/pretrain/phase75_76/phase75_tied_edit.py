"""Exact all-use low-bit rule edits of proper SYN2 source model.
Each symbolic value stores baseline and sparse changed coordinate values
for removing a rule (0) or doubling its unit integer weight (2). Shared
subexpressions and every tied occurrence are evaluated jointly, not
first-order approximated. Source support at all-positive baseline is
closed under these edits. Full raw source native replay is authority.
"""
from phase75_sync_inside import *
from phase75_sync_grammar_fit import h
from itertools import chain
from time import perf_counter
from collections import defaultdict
import json,resource

@dataclass(frozen=True)
class V:
 base:int
 diff:dict
ZERO=V(0,{});ONE=V(1,{})
def plus(X):
 b=0;D={}
 for x in X:
  b+=x.base
  for j,(v,w)in x.diff.items():
   a,c=D.get(j,(0,0));D[j]=(a+v-x.base,c+w-x.base)
 return V(b,{j:(b+a,b+c)for j,(a,c)in D.items()if a or c})
def times(X):
 Z=ONE
 for x in X:
  b=Z.base*x.base;D={}
  for j in set(Z.diff)|set(x.diff):
   a,c=Z.diff.get(j,(Z.base,Z.base));u,v=x.diff.get(j,(x.base,x.base));q=(a*u,c*v)
   if q!=(b,b):D[j]=q
  Z=V(b,D)
 return Z

def getv(x,j,k):return x.diff.get(j,(x.base,x.base))[k]
class EditForest:
 def __init__(self,P):
  assert all(w==1 for w in P.weights);self.P=P;self.W=[V(1,{j:(0,2)})for j in range(len(P.rules))];self.Z={};self.C={};self.F={};self.calls=Counter();self.named=0
 def store(self,D,key,x):
  D[key]=x;self.named+=sys.getsizeof(x)+sys.getsizeof(x.diff)+sum(sys.getsizeof(j)+sys.getsizeof(a)+sys.getsizeof(b)for j,(a,b)in x.diff.items());self.P.check();
  if self.named+self.P.bytes>self.P.memory:raise ResourceLimit("all-use named cache")
  return x
 def total(self,x):
  if x in self.Z:return self.Z[x]
  n=self.P.node(x);u=plus(times(chain((self.W[j],),(self.total(c)for c in C)))for j,C in n.derivations);assert u.base==n.total;self.calls['inside_nodes']+=1;return self.store(self.Z,x,u)
 def count(self,x,y,prefix=False):
  D=self.F if prefix else self.C;k=x,y
  if k in D:return D[k]
  n=self.P.node(x);base=self.P.prefix(x,y)if prefix else self.P.count(x,y)
  if not base:return ZERO
  if prefix and not y:return self.total(x)
  def terms():
   for j,C in n.derivations:
    for E,Q in self.P.target_assignments(self.P.rules[j],C,y,prefix):
     A=dict(E);v=[self.W[j]]
     for i,c in enumerate(C):
      if i in A:v.append(self.count(c,A[i]))
      elif Q is not None and i==Q[0]:v.append(self.count(c,Q[1],True))
      else:v.append(self.total(c))
     yield times(v)
  u=plus(terms());assert u.base==base;self.calls['prefix_nodes'if prefix else'exact_nodes']+=1;return self.store(D,k,u)

def ledger_rows(raw,M,mem,budget):
 P=Inside(M.grammar.decoded,M.weights,mem,budget);E=EditForest(P);R=[]
 for i,c in captures(raw,ends(raw,b'\n'),1,0,1):
  if i>=len(raw)or not c[0]:continue
  x=c[0];n=E.total(x)
  if not n.base:continue
  j=raw.find(b'\n',i);v=ZERO;k=None
  if j<0:v=E.count(x,raw[i:],True);k=(len(raw)-i,1)
  elif j+1==len(raw):v=E.count(x,raw[i:j]);k=(len(raw)-i,1)
  elif raw[j+1]==10:v=E.count(x,raw[i:j]);k=(j+2-i,0)
  R.append((i,n,v,k))
 return R,E

def make_ledger(R,j=None,k=None):
 A=[];matched=0;mass=F(0)
 for i,z,v,p in R:
  a=z.base if j is None else getv(z,j,k);b=v.base if j is None else getv(v,j,k)
  assert 0<=b<=a
  if not a:continue
  T=Counter()
  if b:assert p is not None;T[p]=F(b,a);matched+=1;mass+=F(b,a)
  A.append((i,T))
 return ns_wire(A),dict(active=len(A),matched=matched,matched_mass=float(mass))

def edit(M,j,k):
 if k==0:return WeightedModel(Model(M.base,M.grammar.marker,tuple(v for i,v in enumerate(M.grammar.rules)if i!=j),M.gate),tuple(w for i,w in enumerate(M.weights)if i!=j))
 return WeightedModel(M.grammar,tuple(2 if i==j else w for i,w in enumerate(M.weights)))

def main():
 from mixed_frame_phase73_score import BatchPrepared,logR,avail
 from semantic_shared_renewal_batch import Unresolved
 from semantic_shared_renewal_io import midpoint,nsl_counts
 import math
 t=perf_counter();raw=Path('phase75_scan_fit.raw').read_bytes();J=json.load(open('phase75_scan_score_result.json'));assert h(raw)==J['source_sha'];# Best actual weighted arm; no holdout.
 old=max((r for r in J['rows']if r['arm'].startswith('weighted_')),key=lambda r:F(r['paid_exact'][0]));src=WeightedModel.read(Path('phase75_sync_'+old['arm']+'.head').read_bytes());B=Path('phase75_scan_ppm_copy.bin').read_bytes();M=WeightedModel(Model(B,b'\n',src.grammar.rules,tuple(old['gate'])),src.weights);assert h(M.wire())==old['sha'];d=json.load(open('phase75_scan_ppm_result.json'));a=d['base'];c=d['best'];mem=avail();budget=json.load(open('phase75_sync_acquisition.json'))['budget'];R,E=ledger_rows(raw,M,mem,budget);ns,meta=make_ledger(R);assert h(ns)==json.load(open('phase75_sync_inside_source.json'))['arms'][old['arm'].removeprefix('weighted_')]['ns_sha'];print('compiled',len(R),dict(E.calls),E.named,meta,flush=True);models=[];heads=[];offers=[];label=[];seen={};alias=[]
 for j in range(len(M.weights)):
  for k in (0,1):
   Q=edit(M,j,k);w=Q.wire();assert WeightedModel.read(w).wire()==w
   z,m=make_ledger(R,j,k);fee=len(w)-len(B);key=(h(z),fee)
   if key in seen:assert heads[seen[key]]==z;alias.append((j,k,seen[key]));continue
   u=len(models);seen[key]=u;models.append(Q);heads.append(z);offers.append((u,*Q.gate,fee));label.append((j,0 if k==0 else 2,m))
 prep=perf_counter()-t;P=BatchPrepared('./libsemantic_shared_renewal_batch.so',raw,a['depth'],a['capacity'],c['K'],c['a'],c['b'],mem,budget);start=perf_counter();end=start+budget;rows=[];stats=[];unresolved=[];best=old;selected=M
 # Source model posterior only for proposal ranking. Exact full replay remains authority.
 ab,bb,post=P.posterior(ns,*M.gate,mem,budget);assert nsl_counts(ns)==(len(R),len(R)) and len(bb)==len(R);pp=[midpoint(x)for x in bb];oo=[midpoint(x)for x in ab];basefee=len(M.wire())-len(B);rank=[]
 for u,(j,v,m)in enumerate(label):
  k=0 if v==0 else 1;parts=[];impossible=False;conditional=[]
  for z,p,q in zip(R,pp,oo):
   _,Z,V,_=z;a=getv(Z,j,k);b=getv(V,j,k);assert V.base>0 and Z.base>0
   if not a or not b:
    if p>0:impossible=True
    if not a and q>0:parts.append(q*math.log2(sum(M.gate)/M.gate[0]))
    conditional.append(-math.inf)
   else:
    f=math.log2(b)+math.log2(Z.base)-math.log2(a)-math.log2(V.base);parts.append(p*f);conditional.append(f)
  fee=offers[u][3];Q=-math.inf if impossible else math.fsum(parts)-8*(fee-basefee);C=-math.inf if any(x==-math.inf for x in conditional)else math.fsum(conditional)-8*(fee-basefee);rank.append((Q,C,-fee,u))
 rank.sort(reverse=True);print("proposal order",[(label[u][:2],q,c)for q,c,f,u in rank[:8]],"posterior",post,flush=True)
 def rec(O):
  nonlocal best,selected
  if not O:return
  if perf_counter()>=end:unresolved.extend(O);return
  try:R,S=P.batch(heads,O,min(mem,avail()),max(.001,end-perf_counter()),'auto');stats.append(S)
  except Unresolved:
   if len(O)<=1 or perf_counter()>=end:unresolved.extend(O);return
   k=len(O)//2;rec(O[:k]);rec(O[k:]);return
  for (i,a,b,f),v in zip(O,R):
   H=models[i];w=H.wire();iv=logR(v['relative_paid']);j,new,m=label[i];r=dict(arm='tied_edit',rule=j,new_weight=new,gate=list(H.gate),bytes=len(w),paid_exact=list(map(str,iv)),paid_gain=list(map(float,iv)),sha=h(w),ledger=m);rows.append(r)
   if iv[0]>F(best['paid_exact'][1]):best=r;selected=H;print('incumbent',r,flush=True)
 # Initial one exact highest-priority offer, then measured lane cost. Do not
 # submit all 124 at once and lose every result to the observed timeout.
 old_lane=max(x['total_seconds']/x['candidates']for x in J['stats']);ordered=[offers[u]for q,c,f,u in rank];pos=0
 while pos<len(ordered)and perf_counter()<end:
  remaining=end-perf_counter();n=1 if pos==0 else min(len(ordered)-pos,max(0,int(remaining/old_lane)))
  if not n:break
  a0=perf_counter();oldn=len(rows);rec(ordered[pos:pos+n]);used=perf_counter()-a0;done=len(rows)-oldn;pos+=n
  if done:old_lane=max(old_lane,used/done)
  elif not done:break
 unresolved.extend(ordered[pos:]);P.close();z=selected.wire();Path('phase75_scan_tied_selected.bin').write_bytes(z);O=dict(scope='all-use exact low-bit adjacent edits of fixed grammar, source finite menu only; full source paid raw score',source_sha=h(raw),baseline=old,compile=meta,vector_calls=dict(E.calls),vector_named_bytes=E.named,posterior=post,proposal_ranking=[dict(rule=label[u][0],new_weight=label[u][1],aux=None if not math.isfinite(q)else q,conditional=None if not math.isfinite(c)else c)for q,c,f,u in rank],offered=2*len(M.weights),exact_source_fee_aliases=alias,native_offers=len(offers),rows=rows,batch=stats,unresolved=len(unresolved),selected=best,prepare_seconds=prep,native_prepare_seconds=start-t-prep,seconds=perf_counter()-t);Path('phase75_scan_tied_result.json').write_text(json.dumps(O,indent=2));print('complete',best,'rows',len(rows),'unresolved',len(unresolved),O['seconds'],flush=True)
if __name__=='__main__':main()
