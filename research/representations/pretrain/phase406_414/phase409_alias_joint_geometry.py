"""Actual source-only joint representation+operator support. Raw parent
identity retained; explicit learned reversible key edges are separately
selectable physical operations, not assumed equality. All nonempty path
lengths, no fixed depth. Complete same event-local split control.
No response observation in graph geometry.
"""
from pathlib import Path
from phase402_raw_observer_panel import fields,encode
from phase403_observer_antichain import reach
from raw_typed_grammar import Grammar
from hierarchical_role_lens import RootProvider,Hierarchy,Forest
from hierarchical_relation_acquire import paths
from joint_latent_parse import Limits,Refused
from latent_rule_provenance import Arena
from collections import defaultdict,Counter
import pickle,json,time,sys,resource

def transform(x,a,b):return x[len(a):len(x)-len(b)if b else len(x)] if x.startswith(a)and x.endswith(b)and len(x)>len(a)+len(b)else None

def run(I,G,H,T,sec,cells):
 t=time.monotonic();P=RootProvider(G);L=Limits(sys.maxsize,cells,sec);A=Arena(L);route={};C=defaultdict(dict);S=defaultdict(dict);D=[];cnt=0;stats=Counter();maxanti=0;reason=None
 def bit(r):
  i=route.get(r)
  if i is None:i=len(route);route[r]=i;A.add(4+len(encode(r)))
  return 1<<i
 try:
  for n,f in enumerate(I):
   last={};lastsplit={};out=defaultdict(set);split=defaultdict(set);d=[];bid=0
   for j,w in enumerate(f[:-1]):
    for body,delim in G.blocks(w,bool(j)):
     with Forest(P,H,body,L)as F:
      V=tuple((m.sig[0],F.value(m.ident))for m in F.mentions);pw=tuple(p.wire()for p in paths(F));roles=tuple((j,F.template,p,m.sig[0])for p,m in zip(pw,F.mentions));rv=tuple((j,F.template,p)for p in pw)
      for r,x in zip(rv,V):last[r]=x;lastsplit[r]=(bid,x)
      for i,x in enumerate(V):
       for k,y in enumerate(V):
        b=bit((0,j,F.template,pw[i],pw[k]));out[x].add((y,b));split[bid,x].add(((bid,y),b));stats['ordinary_edges']+=1;L.charge()
      for r,x in zip(roles,V):
       if r in T:
        a,b=T[r];v=transform(x[1],a,b)
        if v is not None and v!=x[1]:
         y=(x[0],v);k=bit((1,r));out[x].add((y,k));out[y].add((x,k));split[bid,x].add(((bid,y),k));split[bid,y].add(((bid,x),k));stats['alias_edges']+=2;L.charge(2)
      if j==len(f)-2:d.append((F.template,pw,delim))
      bid+=1;stats['blocks']+=1;stats['mentions']+=len(V)
   D.append(tuple(d));A.add(1+len(encode(D[-1])));rawgroups=defaultdict(list);spgroups=defaultdict(list)
   for r,x in last.items():rawgroups[x].append(r)
   for r,x in lastsplit.items():spgroups[x].append(r)
   # All possible physical anchor pairs, actual complete prior graph.
   for table,groups,col,name in ((out,rawgroups,C,'shared'),(split,spgroups,S,'split')):
    for x,aa in groups.items():
     Q=reach(x,table,L);maxanti=max(maxanti,max((len(v)for v in Q.values()),default=0))
     for y,bb in groups.items():
      sig=tuple(sorted(Q.get(y,())))
      for a in aa:
       for b in bb:
        k=(a,b)
        if k not in col:A.add(3+len(encode(k)))
        col[k][n]=sig;A.add(2+sum(1+(m.bit_length()+63)//64 for m in sig));stats[name+'_co_present']+=1;stats[name+'_reachable']+=bool(sig)
   cnt+=1
   if cnt%100==0:print('frames',cnt,'routes',len(route),'work',L.used,'seconds',round(time.monotonic()-t,2),flush=True)
 except (Refused,MemoryError,RecursionError)as e:reason=str(e)
 R=dict(scope='actual prior source graph with separately selectable reversible alias edges, raw parent retained, all-length minimal supports; matched event-private split, shared direct actual last input structural phase d; no target',frames=cnt,expected=len(I),complete=cnt==len(I)and not reason,reason=reason,route_types=len(route),alias_route_types=sum(r[0]==1 for r in route),anchor_pairs=len(C),direct_shape_classes=len(set(D)),max_antichain=maxanti,stats=dict(stats),seconds=time.monotonic()-t,named=L.receipt(),RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);A.close();return R,C,S,route,D
if __name__=='__main__':
 I=fields();G=Grammar.read(Path('phase389_consensus_grammar_5.private.bin').read_bytes());P=RootProvider(G);H=Hierarchy.read(Path('phase398_hro_acquisition.whole_hierarchy.private.bin').read_bytes(),P);T=pickle.loads(Path('phase407_lossless_alias_proposal.private.bin').read_bytes());R,C,S,K,D=run(I,G,H,T,float(sys.argv[1]),int(sys.argv[2]));Path('phase409_alias_joint_geometry.json').write_text(json.dumps(R,indent=2));print(json.dumps(R))
 if R['complete']:Path('phase409_alias_joint_geometry.private.bin').write_bytes(pickle.dumps((C,S,K,D),protocol=5))
