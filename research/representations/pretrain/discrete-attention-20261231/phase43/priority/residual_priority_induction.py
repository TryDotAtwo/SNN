"""Code-paid rule induction with residual support and optional learned ordering.
Development-only on prior training data; no old heldout evaluation.
"""
from synchronous_macro import Rule,match,group_arity,arity_plan,available_memory,pack,unpack,seq,V,literal_cost,tok,Grammar
from shared_template_adapter import solve as template_solver
from learned_priority import Ordered,solve as priority_solve
from collections import defaultdict
from pathlib import Path
import time,json,resource
def pack_ordered(v,L,R):
 return b'SGP1'+pack(v,L,R)[4:]
def unpack_ordered(data):
 assert data[:4]==b'SGP1'
 v,G=unpack(b'SGM1'+data[4:]);M=Ordered(G.lits,G.rules)
 assert pack_ordered(v,M.lits,M.rules)==data
 return v,M
def source_menu(T,deadline):
 plan=arity_plan(T);G={};m=[];rate=None;entry=0
 for a,n in plan.items():
  if time.perf_counter()>=deadline:break
  free=available_memory()
  if entry and free is not None and n*entry>free:break
  if rate and n*rate>=deadline-time.perf_counter():break
  t=time.perf_counter();groups,meta=group_arity(T,a,deadline);dt=time.perf_counter()-t
  if meta['evaluated']:rate=dt/meta['evaluated']
  entry=max(entry,meta['max_observed_entry_bytes']);m.append(dict(arity=a,planned=n,**meta))
  for p,R in groups.items():
   # Candidate support only observed subtranslation; no output oracle in deployment.
   X=sorted({x for x,y,v in R})
   D={}
   for x in X:
    for C in match(p,x):
     if all(c in T for c in C):
      D[x]=tuple(T[c]for c in C);break
   if D:G[p]=D
  if not meta['complete_source_menu']:break
 return G,m
def fit_residual(v,T,seconds,initial=None):
 t=time.perf_counter();deadline=t+seconds
 L=dict(T) if initial is None else dict(initial.lits);R=[] if initial is None else list(initial.rules)
 C=Ordered(L,R);assert all(C.decode(x,range(len(R)))==y for x,y in T.items())
 base=len(pack_ordered(v,L,R));now=base;costs={x:literal_cost(x,y)for x,y in T.items()}
 menu,gen=source_menu(T,deadline)
 rounds=[];attempts=0;compiled=0;unresolved=0;seen=0
 while time.perf_counter()<deadline:
  # Residual paid literals induce the support menu, not all old inferences.
  # Rank by actual possible saving for this local move.
  ranked=[]
  for p,D in menu.items():
   X=tuple(x for x in D if x in L)
   if not X:continue
   raw=sum(costs[x]for x in X)+len(V(len(L)))-len(V(len(L)-len(X)))-len(V(len(R)+1))+len(V(len(R)))
   if raw>len(seq(p))+4:ranked.append((-raw,p,X))
  ranked.sort();progress=False;visited=0
  for neg,p,X in ranked:
   if time.perf_counter()>=deadline:break
   if -neg<=len(seq(p))+4:continue
   visited+=1;seen+=1;D=menu[p]
   q=template_solver(tuple((T[x],D[x])for x in X),deadline)
   if not q['complete']:unresolved+=1;continue
   if q['template'] is None:continue
   rule=Rule(p,tuple(q['template']))
   if rule in R or -neg<=len(rule.wire()):continue
   # First try all placements in existing priority order. This is a finite
   # cheap frontier; general compile only if no placement can save code.
   RR=R+[rule];LL=dict(L)
   for x in X:LL.pop(x)
   trials=[]
   A=Ordered(LL,RR)
   for i in range(len(RR)):
    if time.perf_counter()>=deadline:break
    order=tuple(range(i))+(len(R),)+tuple(range(i,len(R)))
    # Restore proposed rows which do not decode correctly under this order.
    newl=dict(LL)
    for x in X:
     if A.decode(x,order)!=T[x]:newl[x]=T[x]
    O=[RR[j]for j in order];size=len(pack_ordered(v,newl,O))
    if size>=now:continue
    B=Ordered(newl,O);attempts+=1
    if all(B.decode(x,range(len(O)))==y for x,y in T.items()):trials.append((size,order,newl,O,'insert'))
   if not trials and time.perf_counter()<deadline:
    # Full removal general priority constraint solver; failed order search
    # is not a theorem against partial removal or another source split.
    q=priority_solve(A,T,deadline=deadline);compiled+=1
    if q['status']=='unresolved':unresolved+=1
    elif q['status']=='optimal':
     O=[RR[j]for j in q['order']];size=len(pack_ordered(v,LL,O))
     if size<now:trials.append((size,q['order'],LL,O,q['backend']))
   if not trials:continue
   size,order,L,R,how=min(trials,key=lambda z:(z[0],z[1]));now=size
   rounds.append(dict(size=now,literals=len(L),rules=len(R),arity=sum(k for k,i in p),backend=how,visited_in_round=visited))
   progress=True;break
  if not progress:break
 G=Ordered(L,R);assert all(G.decode(x,range(len(R)))==y for x,y in T.items())
 vv,G=unpack_ordered(pack_ordered(v,G.lits,G.rules));assert vv==v and all(G.decode(x,range(len(R)))==y for x,y in T.items())
 return G,dict(initial_wire=base,wire=now,literals=len(L),rules=len(R),rounds=rounds,attempts=attempts,full_priority_compiles=compiled,unresolved=unresolved,visited=seen,source_groups=len(menu),generation=gen,seconds=time.perf_counter()-t,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

def selftest():
 # Independent constructed grammar with a binary outer operator and unary
 # suffix: composition order matters. Only raw sampled pairs supplied.
 A=[('aa','A'),('bb','B'),('cc','C')]
 rows=[([a],[y])for a,y in A]
 for a,y in A:rows.append(([a,'r'],[y,y]))
 for a,y in A:
  for b,z in A:
   rows.extend([([a,'c',b],[y,z]),([a,'c',b,'r'],[y,z,z]),([a,'r','c',b],[y,y,z])])
 v,T,I=tok(rows);G,r=fit_residual(v,T,30)
 assert r['wire']<r['initial_wire'];assert all(G.decode(x,range(len(G.rules)))==y for x,y in T.items())
 tests=[(['aa','c','bb','r','r'],['A','B','B','B','B']),(['bb','r','r','c','aa'],['B']*4+['A'])]
 print(json.dumps(dict(**r,constructed_unseen=[G.decode(tuple(I[z]for z in x),range(len(G.rules)))==tuple(I[z]for z in y)for x,y in tests])))
if __name__=='__main__':selftest()
