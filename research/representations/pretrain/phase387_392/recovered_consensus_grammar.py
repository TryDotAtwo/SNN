"""Actual source-only grammar admission: complete finite observed
length/byte incidence consensus offers. Physical code objective chooses
arbitrary resulting arity, never a quality claim. For one-byte reference
space, block minimum reductions are diminishing; exact greedy admission.
General LCS and outside-cap offers deferred, not excluded.
"""
from recovered_source_base import fields,u
from recovered_point_template_proposal import consensus,bloblen
from raw_typed_grammar import Grammar,Template
from collections import Counter,defaultdict
from pathlib import Path
import json,sys,time,resource

def run(G,I,cap):
 t=time.monotonic(); C=Counter();framing=0
 for a,b in I:
  for j,w in enumerate((a,b)):
   X=tuple(G.blocks(w,bool(j)));C.update(x for x,d in X);framing+=len(u(len(X)))+sum(len(u(d))for x,d in X)
 # Role-free outer grammar pool; original grammar retained in candidate set.
 S={};N=Counter();
 for w,n in C.items():
  A=tuple(w)
  for p,y in enumerate(A):
   k=(len(A),p,y);N[k]+=n;S[k]=A if k not in S else tuple(a if a==b else None for a,b in zip(S[k],A,strict=True))
 T={consensus(A)for k,A in S.items()if N[k]>1};T={Template(a)for a in T if len(a)>1 and any(a) and all(a[1:-1])};T.update(G.templates[1:]);base=Grammar(G.tok,G.source_delims,G.query_delims);assert len(base.wire())<=cap<128
 T={a for a in T if len(Grammar(G.tok,G.source_delims,G.query_delims,(a,)).wire())<=cap};V=tuple(C);M=base;old=[1+bloblen(w)for w in V];start=len(M.wire())+framing+sum(C[w]*c for w,c in zip(V,old));length=start
 pref=defaultdict(list);suff=defaultdict(list);P={T0.anchors[0]for T0 in T if T0.anchors[0]};Q={T0.anchors[-1]for T0 in T if T0.anchors[-1]};pl={len(a)for a in P};sl={len(a)for a in Q}
 for j,w in enumerate(V):
  for k in pl:
   if k<=len(w)and w[:k]in P:pref[w[:k]].append(j)
  for k in sl:
   if k<=len(w)and w[-k:]in Q:suff[w[-k:]].append(j)
 R=[];visits=0
 for A in T:
  P0=pref[A.anchors[0]]if A.anchors[0]else range(len(V));Q0=suff[A.anchors[-1]]if A.anchors[-1]else range(len(V));J=P0 if len(P0)<=len(Q0)else Q0;D=[]
  for j in J:
   visits+=1;v=A.match(V[j]);
   if v is None:continue
   c=1+sum(map(bloblen,v))
   if c<old[j]:D.append((j,c))
  if D:R.append((A,tuple(D)))
 out=[];M0=M
 while R:
  best=None;keep=[]
  for A,D in R:
   M2=Grammar(M.tok,M.source_delims,M.query_delims,M.templates+(A,));fee=len(M2.wire())-len(M.wire());g=sum(C[V[j]]*max(0,old[j]-c)for j,c in D)-fee
   # Code-cap deferred; marginal nonpositive can be discarded because
   # old block minima only decrease and every offer's addition cost is
   # unchanged under the one-byte template-count envelope.
   if g<=0:continue
   if len(M2.wire())>cap:continue
   keep.append((A,D));key=(g,A.wire())
   if best is None or key>best[0]:best=(key,A,D,M2)
  if best is None:break
  (gain,_),A,D,M=best;R=[r for r in keep if r[0]!=A];length-=gain
  for j,c in D:old[j]=min(old[j],c)
  out.append((M,length,gain))
  actual=len(M.wire())+framing+sum(C[w]*(len(u(j))+sum(map(bloblen,v)))for w in V for j,v in (M.parse(w),));assert actual==length
 pub=dict(scope='source/query TRAIN input-only consensus grammar acquisition; descriptor objective, not likelihood; all offered consensus templates, other LCS and code-cap routes deferred',fields=2*len(I),blocks=sum(C.values()),distinct_blocks=len(C),incidence_groups=len(S),legal_offers=len(T),matched_template_body_visits=visits,base_bytes=start,final_bytes=length,code_cap=cap,paths=[dict(cp_bytes=len(m.wire()),input_bytes=z,descriptor_gain=g,arity=max(len(t.namespaces)for t in m.templates),templates=len(m.templates))for m,z,g in out],seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 return pub,out
if __name__=='__main__':
 G=Grammar.read(Path(sys.argv[1]).read_bytes());R,out=run(G,fields(),int(sys.argv[3]));Path(sys.argv[2]+'.json').write_text(json.dumps(R,indent=2));
 for j,(m,z,g)in enumerate(out):Path(f'{sys.argv[2]}_{j}.private.bin').write_bytes(m.wire())
 print(json.dumps(R))
