"""Complete all-path positive route-subset reachability signatures on
actual prior graph, arbitrary walk length, no depth sweep. Root+child
lossless observed writer. Physical route ID sets are symbolic, not
learned raw strings. The target raw continuation is NOT consulted until
source-only geometry is frozen. An arbitrary allowed route subset S
reaches y iff one inclusion-minimal support mask is contained in S.
"""
from pathlib import Path
from phase402_raw_observer_panel import fields,encode
from raw_typed_grammar import Grammar
from hierarchical_role_lens import RootProvider,Hierarchy,Forest
from hierarchical_relation_acquire import paths
from joint_latent_parse import Limits,Refused
from latent_rule_provenance import Arena
from collections import defaultdict,Counter,deque
from fractions import Fraction as F
from big_factor_log_intervals import bounded
import sys,time,json,pickle,resource

def reach(x,out,L):
 # Nonempty paths, including genuine cycles. Exact minimal support
 # antichain monotone; no restriction on length or repeated route use.
 H=defaultdict(set);Q=deque()
 def put(v,m):
  A=H[v];L.charge(len(A)+1)
  if any(a&m==a for a in A):return
  keep={a for a in A if not m&a==m};A.clear();A.update(keep);A.add(m);Q.append((v,m))
 for v,m in out.get(x,()):put(v,m)
 while Q:
  v,m=Q.popleft()
  if m not in H[v]:continue
  for y,s in out.get(v,()):L.charge();put(y,m|s)
 return H

def run(inputs,G,H,sec,cells):
 t=time.monotonic();P=RootProvider(G);L=Limits(sys.maxsize,cells,sec);A=Arena(L);route={};cols=defaultdict(dict);cnt=0;stats=Counter();max_antichain=0;reason=None
 try:
  for n,frame in enumerate(inputs):
   last={};out=defaultdict(set);vset=set();J=Arena(L)
   try:
    for j,w in enumerate(frame[:-1]):
     for body,d in G.blocks(w,bool(j)):
      with Forest(P,H,body,L)as T:
       V=tuple((m.sig[0],T.value(m.ident))for m in T.mentions);paths0=tuple(p.wire()for p in paths(T));roles=tuple((j,T.template,p)for p in paths0)
       for r,v in zip(roles,V):last[r]=v;vset.add(v)
       for i,x in enumerate(V):
        for k,y in enumerate(V):
         r=(j,T.template,paths0[i],paths0[k]);idx=route.get(r)
         if idx is None:idx=len(route);route[r]=idx;A.add(4+len(encode(r)))
         out[x].add((y,1<<idx));stats['edge_occurrences']+=1;L.charge()
       stats['blocks']+=1;stats['mentions']+=len(V)
    by=defaultdict(list)
    for r,v in last.items():by[v].append(r)
    for x,aa in by.items():
     R=reach(x,out,L);stats['vertex_anchor_runs']+=1;max_antichain=max(max_antichain,max((len(v)for v in R.values()),default=0))
     for y,bb in by.items():
      sig=tuple(sorted(R.get(y,())))
      for a in aa:
       for b in bb:
        k=(a,b)
        # Distinguish co-present but no path (empty tuple) from absent.
        if k not in cols:A.add(3+len(encode(k)))
        cols[k][n]=sig;A.add(2+sum(1+(m.bit_length()+63)//64 for m in sig));stats['anchor_pair_events']+=1;stats['reachable_events']+=bool(sig)
    cnt+=1
   finally:J.close()
   if cnt%100==0:print('source frames',cnt,'cols',len(cols),'routes',len(route),'work',L.used,'seconds',round(time.monotonic()-t,2),flush=True)
 except (Refused,MemoryError,RecursionError)as e:reason=str(e)
 R=dict(scope='actual full prior raw-graph nonempty arbitrary-route path reachability antichain; no target used in geometry, finite positive operation support, no semantic truth',frames=cnt,expected=len(inputs),complete=cnt==len(inputs)and not reason,reason=reason,anchor_pair_columns=len(cols),physical_routes=len(route),max_antichain=max_antichain,stats=dict(stats),seconds=time.monotonic()-t,named=L.receipt(),RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);A.close();return R,cols,route
if __name__=='__main__':
 I=fields();G=Grammar.read(Path('phase389_consensus_grammar_5.private.bin').read_bytes());P=RootProvider(G);H=Hierarchy.read(Path('phase398_hro_acquisition.whole_hierarchy.private.bin').read_bytes(),P);R,C,K=run(I,G,H,float(sys.argv[1]),int(sys.argv[2]));Path('phase403_observer_antichain.json').write_text(json.dumps(R,indent=2));print(json.dumps(R))
 if R['complete']:Path('phase403_observer_antichain.private.bin').write_bytes(pickle.dumps((C,K),protocol=5))
