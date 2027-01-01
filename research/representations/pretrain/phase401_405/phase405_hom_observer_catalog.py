"""Actual TRAIN prior root+lossless-child graph as anonymous typed FULL
constructor relations and physical latest unary anchors. Complete
positive equality CQ/Datalog support equivalence via mutual homomorphism.
No raw spelling or response in geometry; unresolved comparisons become
unique optimistic classes, never deployed graph fingerprints.
"""
from pathlib import Path
from phase402_raw_observer_panel import fields,encode
from raw_typed_grammar import Grammar
from hierarchical_role_lens import RootProvider,Hierarchy,Forest
from hierarchical_relation_acquire import paths
from anchored_support_orbits import Structure,Catalog
from joint_latent_parse import Limits,Refused
from collections import Counter,defaultdict
from fractions import Fraction as F
from big_factor_log_intervals import bounded
from directed_source_score import ticks
import json,time,sys,pickle,resource

def main(sec,cells):
 t=time.monotonic();I=fields();G=Grammar.read(Path('phase389_consensus_grammar_5.private.bin').read_bytes());P=RootProvider(G);H=Hierarchy.read(Path('phase398_hro_acquisition.whole_hierarchy.private.bin').read_bytes(),P);L=Limits(sys.maxsize,cells,sec);schema={};S=[];counts=Counter();reason=None
 # First source-only full actual relation shape roster; no target access.
 for frame in I:
  R=defaultdict(set);A={};V=set()
  for j,w in enumerate(frame[:-1]):
   for b,d in G.blocks(w,bool(j)):
    with Forest(P,H,b,L)as T:
     vals=tuple((m.sig[0],T.value(m.ident))for m in T.mentions);roles=tuple(p.wire()for p in paths(T));r=(0,j,T.template,roles);ts=tuple(x[0]for x in vals);q=schema.setdefault(r,ts);assert q==ts;R[r].add(vals);V.update(vals);counts['full_rows']+=1
     for p,x in zip(roles,vals):
      k=(1,j,T.template,p);q=schema.setdefault(k,(x[0],));assert q==(x[0],);R[k].add((x,));A[k]=(x,)
  S.append((R,A,V))
 K=tuple(sorted(schema));ports=tuple(schema[k]for k in K);C=Catalog(L,reduce=False);graphs=[];labels=[];N=0
 try:
  for R,A,V in S:
   V=tuple(sorted(V));D={x:i for i,x in enumerate(V)};rh=tuple(tuple(sorted(tuple(D[x]for x in v)for v in R.get(k,())))for k in K);an=tuple(None if k not in A else tuple(D[x]for x in A[k])for k in K);g=Structure(ports,tuple(x[0]for x in V),rh,an,False);labels.append(C.add(g));graphs.append(g);N+=1
   if N%100==0:print('source graphs',N,'classes',len(set(labels)),'seconds',round(time.monotonic()-t,2),flush=True)
 except (Refused,MemoryError,RecursionError)as e:reason=str(e)
 receipt=C.receipt();C.close();out=dict(scope='actual TRAIN pretarget anonymous rooted full typed primitive graph; all positive equality CQ/positive Datalog support equivalence; no inequality/count/raw witness semantics',frames=N,expected=len(I),complete=N==len(I),reason=reason,physical_routes=len(K),full_relation_shapes=sum(k[0]==0 for k in K),latest_anchor_routes=sum(k[0]==1 for k in K),observed_full_rows=counts['full_rows'],geometry=receipt,named=L.receipt(),seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 if N==len(I):
  Y=tuple(f[-1]for f in I);B=Counter();F0=Counter();groups=defaultdict(Counter)
  for i,(x,y)in enumerate(zip(labels,Y)):
   p=(B[y]+F(1,1<<(9*len(y)+1)))/(i+1);F0[p.numerator]-=1;F0[p.denominator]+=1;B[y]+=1;groups[x][y]+=1
  l,h,_=bounded(F0.items(),F(1,128));F1=Counter()
  for q in groups.values():
   n=sum(q.values());F1[n]+=n
   for c in q.values():F1[c]-=c
  a,b,_=bounded(F1.items(),F(1,128));out.update(observed_classes=len(groups),mixed_response_classes=sum(len(q)>1 for q in groups.values()),mixed_response_events=sum(sum(q.values())for q in groups.values()if len(q)>1),max_class_size=max(sum(q.values())for q in groups.values()),baseline_NLL_bits=[float(l),float(h)],free_pure_static_head_NLL_bits=[float(a),float(b)],free_pure_static_raw_gain_upper=float(h-a));Path('phase405_hom_observer_graphs.private.bin').write_bytes(pickle.dumps((K,graphs,labels),protocol=5))
 Path('phase405_hom_observer_catalog.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
if __name__=='__main__':main(float(sys.argv[1]),int(sys.argv[2]))
