"""Actual pretarget raw span normalization proposals from COMPLETE observed
cross-role nonempty substring incidence, not a supplied morphological rule.
A typed role map retains the parent raw identity and exact reversible
base+residual string description. Candidate priority source dictionary
cost only; no response labels used. No semantic equality claim.
"""
from pathlib import Path
from phase402_raw_observer_panel import fields,encode,blob
from raw_typed_grammar import Grammar
from hierarchical_role_lens import RootProvider,Hierarchy,Forest
from hierarchical_relation_acquire import paths
from joint_latent_parse import Limits,Refused
from recovered_source_base import u
from collections import defaultdict,Counter
import json,time,sys,resource,pickle

def run(sec,cells):
 start=time.monotonic();I=fields();G=Grammar.read(Path('phase389_consensus_grammar_5.private.bin').read_bytes());P=RootProvider(G);H=Hierarchy.read(Path('phase398_hro_acquisition.whole_hierarchy.private.bin').read_bytes(),P);L=Limits(sys.maxsize,cells,sec);C=defaultdict(Counter);E=[];V=defaultdict(set)
 for f in I:
  Q=[]
  for j,w in enumerate(f[:-1]):
   for b,d in G.blocks(w,bool(j)):
    with Forest(P,H,b,L)as T:
     for m,p in zip(T.mentions,paths(T)):
      x=T.value(m.ident);r=(j,T.template,p.wire(),m.sig[0]);
      if x:C[r][x]+=1;V[x].add(r);Q.append((r,x))
  E.append(Q)
 A=tuple(sorted(V));ids={w:i for i,w in enumerate(A)};by=defaultdict(list)
 for x in A:by[x[:1]].append(x)
 offers=defaultdict(set);vis=0
 for r,Q in C.items():
  for x in Q:
   # All actual contained nonempty raw values observed in another role.
   # Every occurrence gives a genuine reversible factorization.
   for y in A:
    if len(y)>=len(x)or not any(s!=r for s in V[y]):continue
    L.charge();vis+=1;p=x.find(y)
    while p>=0:
     a,b=x[:p],x[p+len(y):];offers[(r,a,b)].add(x);p=x.find(y,p+1);L.charge()
 def key(x,a,b):
  if not x.startswith(a)or not x.endswith(b)or len(x)<=len(a)+len(b):return None
  return x[len(a):len(x)-len(b)if b else len(x)]
 rows=[];allpos=0
 for (r,a,b),X in offers.items():
  W=b'ALR1'+encode(r)+blob(a)+blob(b);fee=len(W);pay=[];total=-fee
  for x in X:
   y=key(x,a,b);assert y is not None and a+y+b==x and y in ids
   # Actual reversible dictionary reference to pre-existing other-role
   # key vs independently storing raw value. Literal fallback retained.
   g=len(blob(x))-(1+len(u(ids[y])));
   if g>0:total+=g;pay.append((x,y))
  if total>0:allpos+=1;rows.append((total,r,a,b,W,tuple(pay)))
 rows.sort(key=lambda x:(-x[0],x[4]));sel={};
 for q in rows:sel.setdefault(q[1],q)
 # Distinguish raw identity vs shared derived key route, on actual
 # chronological completed field events. Never use current response.
 cnt=Counter();pairhist=Counter();
 for Q in E:
  raw=defaultdict(set);norm=defaultdict(set)
  for r,x in Q:
   old=(r[-1],x);q=sel.get(r);y=key(x,q[2],q[3])if q else None;v=(r[-1],y if y is not None else x)
   # Key type preserves old namespace; novel matches cannot be claimed
   # across different actual type sorts unless separately learned.
   rawhit=any(s!=r for s in raw[old]);newhit=any(s!=r for s in norm[v]);cnt['events']+=1;cnt['raw_cross_role_prior']+=rawhit;cnt['derived_cross_role_prior']+=newhit;cnt['new_prior']+=newhit and not rawhit;cnt['lost_prior']+=rawhit and not newhit;cnt['changed']+=y is not None and y!=x
   raw[old].add(r);norm[v].add(r)
 R=dict(scope='actual complete pretarget role raw-span cross-role substring incidence, source-only reversible dictionary alias proposals; parent raw identity retained; no response semantic claim',frames=len(I),roles=len(C),distinct_global_values=len(A),distinct_role_value_sum=sum(len(q)for q in C.values()),actual_containment_pair_visits=vis,offered_transforms=len(offers),positive_descriptor_transforms=allpos,selected_roles=len(sel),selected_descriptor_gain_bytes=sum(x[0]for x in sel.values()),selected_wire_bytes=sum(len(x[4])for x in sel.values()),actual_derived_geometry=dict(cnt),top=[dict(desc_gain=x[0],role=list(x[1][:2]),path_bytes=len(x[1][2]),affix_bytes=len(x[2])+len(x[3]),distinct_paid=len(x[5]))for x in list(sel.values())[:12]],seconds=time.monotonic()-start,named=L.receipt(),RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 Path('phase407_lossless_alias_proposal.json').write_text(json.dumps(R,indent=2));Path('phase407_lossless_alias_proposal.private.bin').write_bytes(pickle.dumps({r:(v[2],v[3])for r,v in sel.items()},protocol=5));print(json.dumps(R))
if __name__=='__main__':run(float(sys.argv[1]),int(sys.argv[2]))
