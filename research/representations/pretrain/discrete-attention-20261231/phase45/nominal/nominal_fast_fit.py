"""Resource-derived exact source proposal fast path and recoverable training.
No benchmark syntax, no test bodies or labels. Same NGP1 semantics.
"""
from nominal_grammar import SliceRule,NominalGrammar,wire,read,best_decomp
from nominal_slice import Orbit,mobile_candidates,shortest_slices,execute,seq,uv
from synchronous_macro import V,seq as sourcewire,tok
from collections import defaultdict
from pathlib import Path
import time,json,resource,os,hashlib

def fast_best_decomp(x,T,O,copy):
 n=len(x)
 # All variable indices and source atom-count prefix fit in one ULEB byte.
 # If not, use the exact general state (position,arity,count).
 if n>=64:return best_decomp(x,T,O,copy)
 spans=[[]for _ in x]
 for i in range(n):
  a=[];names=[];ids={};allmobile=True
  for j in range(i+1,n+1):
   t=x[j-1]
   if t>=O.base:
    if t not in ids:ids[t]=O.base+len(names);names.append(t)
    a.append(ids[t])
   else:a.append(t);allmobile=False
   if i==0 and j==n:continue
   y=T.get(tuple(a))
   if y is not None:y=O.expand(y,names)
   elif copy and allmobile:y=x[i:j]
   else:continue
   spans[i].append((j,y))
 # Cost only position and whether at least one variable has appeared.
 # Ties may choose a distinct equal-cost proposal; no global tie-optimality claim.
 D=[{}for _ in range(n+1)];D[0][False]=(0,(),())
 def put(j,k,v):
  old=D[j].get(k)
  if old is None or (v[0],v[1])<(old[0],old[1]):D[j][k]=v
 for i in range(n):
  for used,(b,P,C) in D[i].items():
   a=(0,x[i]);put(i+1,used,(b+len(V(2*x[i])),P+(a,),C))
   for j,y in spans[i]:
    a=(1,len(C));put(j,True,(b+1,P+(a,),C+(y,)))
 q=D[n].get(True)
 if q is None:return None
 b,P,C=q;assert len(P)>=2 and len(sourcewire(P))==b+1
 return P,C

def solve_group(instances,deadline,encoding='gamma'):
 """Exact witness refinement: subset optimum is lower, verify all rows.
 Any full-valid subset optimum is globally optimal for declared observed
 template syntax and actual payload, not merely a heuristic subset fit.
 """
 X=tuple(instances);assert X
 # Lowest output length first reduces initial exact product cost. Deterministic
 # witness is first mismatch, not a target-result-dependent data subset.
 first=min(range(len(X)),key=lambda i:(len(X[i][0]),i));S=[X[first]];used={first};calls=0
 while True:
  if time.perf_counter()>=deadline:return dict(status='unresolved',calls=calls,witness_rows=len(S))
  q=shortest_slices(S,deadline=deadline,encoding=encoding);calls+=1
  if q['status']!='optimal':return dict(q,calls=calls,witness_rows=len(S))
  T=q['template'];bad=next((i for i,(y,C)in enumerate(X)if execute(T,C)!=y),None)
  if bad is None:return dict(q,calls=calls,witness_rows=len(S),group_rows=len(X))
  assert bad not in used;S.append(X[bad]);used.add(bad)

def atomic(path,b):
 q=Path(str(path)+'.tmp');q.write_bytes(b);os.replace(q,path)
def fit(v,pairs,seconds,out):
 out=Path(out);out.mkdir(exist_ok=True);st=time.perf_counter();end=st+seconds
 O=Orbit(len(v),mobile_candidates(pairs));T=O.dictionary(pairs)
 if T is None:return dict(status='conflicting_nominal_orbit')
 L=dict(T);R=[];copy=True
 L={x:y for x,y in L.items()if not(x and all(t>=O.base for t in x)and y==x)}
 baseline=len(wire(v,O,L,R,copy));now=baseline
 # Recompute only from a verified saved CP, never from partial unverified edits.
 cp=out/'nominal.ngp';journal=out/'progress.json'
 old={}
 if journal.exists():
  old=json.loads(journal.read_text());saved=out/old['checkpoint_file'];data=saved.read_bytes();assert hashlib.sha256(data).hexdigest()==old['checkpoint_sha256']
  vv,G=read(data);assert vv==v and G.O.mobile==O.mobile and G.copy==copy
  assert all(G.canonical(x)==y for x,y in T.items())
  L,R=dict(G.L),list(G.R);now=len(data);assert now==old['wire']
 groups=defaultdict(dict);visited=0
 rows=sorted(T.items(),key=lambda z:(len(z[0]),z[0]))
 gen_start=time.perf_counter()
 for x,y in rows:
  if time.perf_counter()>=end:break
  visited+=1;a=fast_best_decomp(x,T,O,copy)
  if a is not None:P,C=a;groups[P][x]=C
  # Actual measured progress persisted, not training result.
  if visited==len(rows) or visited%(max(1,(len(rows)+9)//10))==0:
   print(json.dumps(dict(stage='source_menu',visited=visited,total=len(rows),groups=len(groups),seconds=time.perf_counter()-gen_start)),flush=True)
 gen_time=time.perf_counter()-gen_start
 rounds=list(old.get('rounds',[]));trials=old.get('trials',0);unresolved=old.get('unresolved',0);solver_calls=old.get('solver_calls',0);witness_rows=old.get('witness_rows',0)
 def checkpoint(final=False):
  b=wire(v,O,L,R,copy);assert len(b)==now
  q=dict(status='fit_exact' if final else 'checkpoint_exact',baseline_orbit_wire=baseline,wire=now,raw_pairs=len(pairs),orbit_pairs=len(T),mobile=len(O.mobile),literals=len(L),rules=len(R),source_rows_visited=visited,source_menu_complete=visited==len(T),source_groups=len(groups),trials=trials,unresolved=unresolved,solver_calls=solver_calls,witness_rows=witness_rows,rounds=rounds,source_menu_seconds=gen_time,seconds=time.perf_counter()-st,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
  sha=hashlib.sha256(b).hexdigest();name='checkpoint-'+sha+'.ngp';p=out/name
  if not p.exists():atomic(p,b)
  assert hashlib.sha256(p.read_bytes()).hexdigest()==sha
  q.update(checkpoint_file=name,checkpoint_sha256=sha)
  atomic(journal,json.dumps(q,indent=2).encode())
  if final:atomic(cp,b)
  print(json.dumps(q),flush=True)
  return q
 while time.perf_counter()<end:
  rank=[]
  for P,D in groups.items():
   X=tuple(x for x in D if x in L)
   if not X:continue
   potential=sum(len(seq(x))+len(seq(L[x]))for x in X)+len(uv(len(L)))-len(uv(len(L)-len(X)))
   if potential>len(sourcewire(P))+4:rank.append((-potential,P,X))
  rank.sort();progress=False
  for neg,P,X in rank:
   if time.perf_counter()>=end:break
   result=solve_group([(T[x],groups[P][x])for x in X],end)
   solver_calls+=result['calls'];witness_rows+=result['witness_rows']
   if result['status']=='unresolved':unresolved+=1;continue
   if result['template'] is None:continue
   rule=SliceRule(P,result['template'],'gamma')
   if rule in R or len(rule.wire())>=-neg:continue
   LL=dict(L)
   for x in X:LL.pop(x)
   trials_for_rule=[]
   for i in range(len(R)+1):
    if time.perf_counter()>=end:break
    RR=R[:i]+[rule]+R[i:];G=NominalGrammar(O,LL,RR,copy);A=dict(LL)
    for x in X:
     if G.canonical(x)!=T[x]:A[x]=T[x]
    n=len(wire(v,O,A,RR,copy));trials+=1
    if n>=now:continue
    G=NominalGrammar(O,A,RR,copy)
    # Retained fixed literal targets already known exact; all other roots
    # include previous nonliteral fits. Literal priority gives exact proof.
    if all(G.canonical(x)==y for x,y in T.items()if x not in A):
     assert all(T[x]==y for x,y in A.items())
     trials_for_rule.append((n,i,A,RR))
   if not trials_for_rule:continue
   now,_,L,R=min(trials_for_rule,key=lambda q:q[:2]);rounds.append(dict(wire=now,literals=len(L),rules=len(R),arity=sum(k for k,i in P),witnesses=result['witness_rows'],full_group=result['group_rows']));checkpoint();progress=True;break
  if not progress:break
 G=NominalGrammar(O,L,R,copy);assert all(G.canonical(x)==y for x,y in T.items());assert all(G.decode(x)==y for x,y in pairs)
 vv,G=read(wire(v,O,L,R,copy));assert vv==v and all(G.decode(x)==y for x,y in pairs)
 return checkpoint(True)

def main():
 from pcfg_protocol import pairs
 import argparse
 a=argparse.ArgumentParser();a.add_argument('src');a.add_argument('tgt');a.add_argument('out');a.add_argument('--seconds',type=float,required=True);p=a.parse_args()
 raw=pairs(p.src,p.tgt);v,T,I=tok(raw);print(json.dumps(dict(stage='start',rows=len(raw),unique=len(T),vocab=len(v))),flush=True)
 r=fit(v,list(T.items()),p.seconds,p.out);print(json.dumps(r),flush=True)
if __name__=='__main__':main()
