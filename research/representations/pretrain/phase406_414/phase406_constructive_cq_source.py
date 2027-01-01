"""Actual source-born minimal positive CQ rules from same raw-query
opposing raw continuation contrasts; no semantic target features, no
names in query. Proof-guided minimal deletion, not path family sweep.
All offered actual rules scored on all TRAIN raw responses, full code
and learned row state; no prior/fresh frozen evaluation.
"""
from pathlib import Path
from phase402_raw_observer_panel import fields,encode,state_wire,blob
from constructive_cq_birth import construct,Pattern
from raw_typed_grammar import Grammar
from hierarchical_role_lens import RootProvider,Hierarchy
from hierarchical_relation_provider import Path as RolePath,Projection
from hierarchical_relation_acquire import project_writer
from causal_native_package import Reader,finish
from recovered_source_base import u
from joint_latent_parse import Limits,Refused
from directed_source_score import ticks
from collections import defaultdict,Counter
from functools import lru_cache
from fractions import Fraction as F
import pickle,json,time,sys,resource

def readpath(w):
 R=Reader(w);p=RolePath.read(R);finish(R,p.wire());return p

def make_codec(K,P,H):
 # To preserve actual FULL relation shape, retain all possible observed
 # physical paths of its root template, not merely paths named in the
 # selected row. Unary projections only need their own dependency.
 allpaths=defaultdict(set)
 for r in K:
  if r[0]==0:allpaths[r[2]].update(r[3])
  else:allpaths[r[2]].add(r[3])
 @lru_cache(maxsize=None)
 def wire(Q):
  R=sorted({a.route for a in Q.atoms}|{r for r,p,v in Q.bindings});J={r:i for i,r in enumerate(R)};D=[]
  for rid in R:
   k=K[rid];t=k[2]
   if k[0]==0:D.extend(Projection(t,(readpath(p),))for p in allpaths[t])
   else:D.append(Projection(t,(readpath(k[3]),)))
  W=project_writer(P,H,tuple(dict.fromkeys(D)));c=b'CQR1'+blob(W.wire())+u(len(R))+b''.join(blob(encode(K[r]))for r in R)+u(len(Q.types))+b''.join(map(u,Q.types))+u(len(Q.bindings))+b''.join(u(J[r])+u(p)+u(v)for r,p,v in Q.bindings)+u(len(Q.atoms))+b''.join(u(J[a.route])+u(len(a.args))+b''.join(map(u,a.args))for a in Q.atoms)
  return c,len(W.lenses)
 return wire

def main(sec,cells):
 t=time.monotonic();I=fields();Y=tuple(f[-1]for f in I);K,G,classes=pickle.loads(Path('phase405_hom_observer_graphs.private.bin').read_bytes());assert len(G)==len(I)==1000;rawG=Grammar.read(Path('phase389_consensus_grammar_5.private.bin').read_bytes());P=RootProvider(rawG);H=Hierarchy.read(Path('phase398_hro_acquisition.whole_hierarchy.private.bin').read_bytes(),P);W=make_codec(K,P,H);L=Limits(sys.maxsize,cells,sec);A=defaultdict(list);N=0
 for i,f in enumerate(I):A[f[-2]].append(i)
 pairs=tuple((i,j)for a in A.values()for i in a for j in a if i<j and Y[i]!=Y[j]);cand={};stats=Counter();reason=None
 try:
  for i,j in pairs:
   for x,y in ((i,j),(j,i)):
    r=construct(G[x],G[y],L,price=lambda q:len(W(q)[0]),owner_certified=True);stats[r.status]+=1;stats['deletion_tests']+=r.tests;stats['complete_minimal']+=r.complete;N+=1
    if r.pattern is None:continue
    q=r.pattern;cp,n=W(q);key=cp
    if key not in cand:cand[key]=(q,n,Counter())
    cand[key][2]['births']+=1
   if N%100==0:print('contrast directions',N,'of',2*len(pairs),'candidates',len(cand),'seconds',round(time.monotonic()-t,2),flush=True)
 except (Refused,MemoryError,RecursionError)as e:reason=str(e)
 # Score actual full TRAIN response for every complete finite born
 # structural query. Shared observed partition quotient, same proper
 # old whole-field fallback and direct no-atom guards.
 B=Counter();old=[];yids={x:i for i,x in enumerate(sorted(set(Y)))};M=len(Y)
 for i,y in enumerate(Y):old.append((B[y]+F(1,1<<(9*len(y)+1)))/(i+1));B[y]+=1
 @lru_cache(maxsize=None)
 def step(i,n,c):return ticks((1+F(c)/old[i])/(n+1),24)if n else (0,0)
 @lru_cache(maxsize=None)
 def score(V):
  C=defaultdict(Counter);N=Counter();a=b=0
  for i,(v,y)in enumerate(zip(V,Y)):
   l,h=step(i,N[v],C[v][y]);a+=l;b+=h;C[v][y]+=1;N[v]+=1
  return a,b
 best={};scores=0;pruned=0;rawbest={};paid=0;S=1<<24
 try:
  for cp,(q,n,birth)in cand.items():
   # Same absent required anchor -> explicit missing, not false proof.
   V=tuple(None if (r:=q.value(g,L))is None else int(r)for g in G);a,b=score(V);state=state_wire(V,Y,{},yids);fee=8*(len(cp)+len(state));p=a/S-fee;scores+=1;paid+=p>0;mode='direct'if not q.atoms else 'one_atom'if len(q.atoms)==1 else 'composed';R=dict(mode=mode,bindings=len(q.bindings),atoms=len(q.atoms),variables=len(q.types),writer_lenses=n,cp_bytes=len(cp),state_bytes=len(state),raw_gain=[a/S,b/S],paid=[p,b/S-fee],positive=sum(v==1 for v in V),missing=sum(v is None for v in V),births=birth['births']);key=(p,-fee,cp)
   if mode not in best or key>best[mode][0]:best[mode]=(key,R,cp,state)
   if mode not in rawbest or a>rawbest[mode][0]:rawbest[mode]=(a,R)
   if scores%50==0:print('scored',scores,'of',len(cand),'seconds',round(time.monotonic()-t,2),flush=True)
 except (Refused,MemoryError,RecursionError)as e:reason=str(e)
 O=dict(scope='actual same raw query opposing raw response TRAIN pairs, constructive anonymous typed CQ proof deletion, complete all-source paid proper raw field point score for finite born candidates; no test/semantic labels',frames=len(I),query_groups=len(A),opposite_pairs=len(pairs),directions_expected=2*len(pairs),directions=N,birth_stats=dict(stats),distinct_candidate_code=len(cand),scored=scores,complete=N==2*len(pairs)and scores==len(cand)and not reason,reason=reason,positive_paid=paid,mode_best=[best[k][1]for k in sorted(best)],raw_best=[rawbest[k][1]for k in sorted(rawbest)],score_cache=score.cache_info()._asdict(),named=L.receipt(),seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path('phase406_constructive_cq_source.json').write_text(json.dumps(O,indent=2));print(json.dumps(O))
 for k,(_,r,cp,state)in best.items():Path(f'phase406_{k}.cp.private.bin').write_bytes(cp);Path(f'phase406_{k}.state.private.bin').write_bytes(state)
if __name__=='__main__':main(float(sys.argv[1]),int(sys.argv[2]))
