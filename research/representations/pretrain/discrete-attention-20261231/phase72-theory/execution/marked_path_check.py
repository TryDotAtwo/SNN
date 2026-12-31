from marked_path import *
from itertools import combinations,product
from time import perf_counter
import json,resource
T0=perf_counter()
def paths(D):
    out=[]
    def visit(u,p,w):
        if u==D.t:out.append((p,w));return
        for i in D.out[u]:
            e=D.edges[i];visit(e.v,p+(i,),w*e.w)
    visit(D.s,(),F(1));return out
def route_ref(D,mode):
    z=defaultdict(F)
    for p,w in paths(D):
        if not p:continue
        s=p[:1] if mode==0 else p[-1:] if mode==1 else p
        for i in s:z[D.edges[i].key]+=w/len(s)
    return norm_sparse(z.items())
Es=[Edge(0,1,0,F(2)),Edge(0,1,1,F(3)),Edge(0,2,2,F(1,2)),Edge(1,3,0,F(2,3)),Edge(2,3,1,F(4)),Edge(3,4,3,F(1)),Edge(1,4,2,F(2))]
D=PathDAG(5,Es,0,4)
Q=PathDAG.shortest(Es,0,4)
P=PathDAG(5,Es[:-1],0,4)
for d in (D,Q,P,PathDAG(2,(),0,1),PathDAG(1,(),0,0)):
 for mode in range(3):assert d.route(mode)==route_ref(d,mode)
assert D.L is None and P.L==3 and Q.L==2
E=[(F(1,3),F(2,3)),(F(0),F(1)),(F(1),F(0)),(F(1,4),F(3,4))]
E2=E.copy();E2[0]=(F(1,2),F(1,2))
R=((F(2,3),F(1,3)),(F(1,5),F(4,5)));g=(F(1,3),F(1,6),F(1,2));b=(F(1,2),F(1,2))
C=(D.routes(),Q.routes(),P.routes(),D.routes(),((),(),()))
B=MarkBank(C);old=B.run(E,g,b,R);B.commit()
new=B.run(E2,g,b,R);dirty=B.candidate['dirty']
X=MarkBank(C);assert X.run(E2,g,b,R)==new
assert B.changed_contexts()==tuple(i for i,(a,b0) in enumerate(zip(old,new)) if a!=b0)
G=tuple((F(i+1,7),F(5-i,11)) for i in range(len(C)))
cre=B.credit(G);direct=[[F(0)]*2 for e in E]
for i,rs in enumerate(C):
 for j,row in enumerate(rs):
  den=sum(w for _,w in row)
  for e,w in row:
   for h in range(2):direct[e][h]+=g[j]*F(w,den)*dot(G[i],R[h])
assert cre['edge_adj']==tuple(map(tuple,direct))
assert sum(cre['route_counts'])==sum(dot(p,v) for p,v in zip(old,G))
assert sum(x for row in cre['edge_counts'] for x in row)+dot(cre['base_grad'],b)==sum(dot(p,v) for p,v in zip(old,G))
assert all(p[0]<=u for p,u in zip(new,event_upper(B,[0],F(3,2),[0])))
# Split exact row formula after readout (use edge2 assigned same group? only edge0 old id).
AB=split_coefficients(B,[0,1,2,3],0,{0},g)
theta=tuple(sum(E[0][h]*R[h][y] for h in range(2)) for y in range(2))
theta2=tuple(sum(E2[0][h]*R[h][y] for h in range(2)) for y in range(2))
assert split_law(old,AB,theta,theta,theta2)==new and split_invisible(AB)
assert not split_invisible(((F(1,3),F(1,2)),(F(1,4),F(1,2))))
assert lexical_credit(cre['edge_adj'],[((0,1),),((1,1),),((0,1),),((1,1),)],E[:2])==tuple(tuple(direct[i][h]+direct[i+2][h] for h in range(2)) for i in range(2))
# All mark subset/latent state traces with exact independent parameter derivatives.
K=(((F(2,3),F(1,3)),(F(1),F(0))),((F(0),F(1)),(F(1,7),F(6,7))))
def brute_fold(D,k,om,E,K,R,G):
 y=zvec(2);eg=[zvec(2) for e in E];kg=[[zvec(2) for _ in range(2)] for _ in range(2)];rg=[zvec(2) for _ in range(2)]
 Z=F(0)
 for p,w in paths(D):
  for J in combinations(range(len(p)),k):
   w0=w
   for j in J:w0*=om[j]
   Z+=w0
   ids=[D.edges[p[j]].key for j in J]
   for vals in product(range(2),repeat=k):
    for states in product(range(2),repeat=k-1):
     h=(vals[0],)+states
     factors=[(eg[e],v,E[e][v]) for e,v in zip(ids,vals)]
     factors.extend((kg[h[j-1]][vals[j]],h[j],K[h[j-1]][vals[j]][h[j]]) for j in range(1,k))
     for c in range(2):
      terms=factors+[(rg[h[-1]],c,R[h[-1]][c])]
      v=w0
      for t,z,p0 in terms:v*=p0
      y[c]+=v
      for m,(target,z,p0) in enumerate(terms):
       v=w0*G[c]
       for n,(_,_,a) in enumerate(terms):
        if n!=m:v*=a
       target[z]+=v
 def div(z,n):
  if not n:return z/Z
  return tuple(div(x,n-1) for x in z)
 return div(y,1),dict(edge_adj=div(eg,2),kernel_adj=div(kg,3),readout_grad=div(rg,2))
checks=0
for d in (P,Q):
 for k in range(1,d.L+1):
  for om in (tuple(F(1) for j in range(d.L)),tuple(F(j+1,3) for j in range(d.L))):
   Fd=MarkedFold(d,k,om);p=Fd.run(E,K,R);a=Fd.credit(G[0]);v,b0=brute_fold(d,k,om,E,K,R,G[0]);assert p==v and a==b0,(p,v,a,b0)
   if k==1 and len(set(om))==1:
    mb=MarkBank(((d.route(2),),));assert mb.run(E,(F(1),),b,R)[0]==p;mb.commit();assert mb.credit((G[0],))['edge_adj']==a['edge_adj']
   checks+=1
# Same alias on disjoint branches safe, serial same alias must refuse.
d=PathDAG(4,[Edge(0,1,0,F(1),'A'),Edge(0,2,0,F(1),'A'),Edge(1,3,1),Edge(2,3,1)],0,3)
assert d.independent_alias_safe(2,(F(1),F(1)))
d=PathDAG(3,[Edge(0,1,0,F(1),'A'),Edge(1,2,0,F(1),'A')],0,2)
assert not d.independent_alias_safe(2,(F(1),F(1)))
try:MarkedFold(d,2,persistent=True);raise AssertionError()
except Refused:pass
assert MarkedFold(d,1,persistent=True).run(E,K,R)
# Deep exponentially many paths but no path enumeration: 100 distinct branching stages.
t=perf_counter();N=100;ee=[Edge(i,i+1,k,F(1)) for i in range(N) for k in range(2)]
BG=Budget();D1=PathDAG(N+1,ee,0,N,BG);rs=D1.routes(BG)
assert D1.Z==2**N and rs==(((0,1),(1,1)),)*3
p=MarkBank((rs,));v=p.run(E,g,b,R)
assert v[0]==tuple(sum((E[0][h]+E[1][h])*R[h][y]/2 for h in range(2)) for y in range(2))
try:PathDAG(N+1,ee,0,N,Budget(work=50));raise AssertionError()
except Refused:pass
print(json.dumps(dict(route_parity=15,fold_and_reverse_parity=checks,dirty_routes=dirty,large=dict(depth=N,path_count=str(D1.Z),vertices=D1.n,edges=len(ee),named_work=BG.work,peak_records=BG.peak_records,seconds=perf_counter()-t),seconds=perf_counter()-T0,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)))
