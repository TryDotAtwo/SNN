
from random import Random
rng=Random(805);controls=0
def brute(n,seg,L,R,W,stop,single):
 E=[[] for _ in range(n+1)]
 for e in seg:E[e.p].append(e)
 J=defaultdict(F);missing=F(0)
 def visit(p,st,label,w):
  nonlocal missing
  if p==n:
   w*=stop
   if st==2:J[label]+=w
   elif st==1 and single:J[label,label]+=w
   else:missing+=w
   return
  for e in E[p]:
   a,b=e.p,e.q
   l=[(u,s,x) for (v,u),row in L.items() if a<=v<u<=b for s,x in row.items() if x]
   r=[(v,t,y) for (v,u),row in R.items() if a<=v<u<=b for t,y in row.items() if y]
   lz=sum(x for u,s,x in l);rz=sum(y for v,t,y in r)
   pp=[(s,t,x*y*W.get((u,v),0)) for u,s,x in l for v,t,y in r if W.get((u,v),0)]
   pz=sum(x for s,t,x in pp)
   if st==0:
    z,f,g=mode(e.weight,e.t0,(True,e.copy and lz>0,e.copy and pz>0))
    if z:visit(b,0,None,w*z)
    if f:
     for u,s,x in l:visit(b,1,s,w*f*x/lz)
    if g:
     for s,t,x in pp:visit(b,2,(s,t),w*g*x/pz)
   elif st==1:
    z,t=mode(e.weight,e.t1,(True,e.copy and rz>0))
    if z:visit(b,1,label,w*z)
    if t:
     for v,s,x in r:visit(b,2,(label,s),w*t*x/rz)
   else:visit(b,2,label,w*e.weight)
 visit(0,0,None,F(1));return dict(J),missing
for case in range(60):
 n=rng.randrange(1,6);q=bytes(rng.randrange(2)+97 for _ in range(n))
 L={(a,b):{q[a:b]:F(rng.randrange(4))} for a in range(n) for b in range(a+1,n+1)}
 R={(a,b):{q[a:b]:F(rng.randrange(4))} for a in range(n) for b in range(a+1,n+1)}
 W={(u,v):F(rng.randrange(3)) for u in range(n+1) for v in range(u,n+1)}
 E=[]
 for a in range(n):
  for b in range(a+1,n+1):
   if b==a+1 or rng.randrange(3)==0:E.append(Segment(a,b,F(rng.randrange(1,4),4),bool(rng.randrange(2)),tuple(rng.randrange(3) for _ in range(3)),tuple(rng.randrange(3) for _ in range(2))))
 W=positive(W);L={p:positive(r) for p,r in L.items()};R={p:positive(r) for p,r in R.items()}
 for single in (False,True):
  J=marks(n,E,L,R,W,F(1,2),single);ref,missing=brute(n,E,L,R,W,F(1,2),single)
  assert J.pairs()==ref,(case,single,J.pairs(),ref)
  assert J.missing==missing
  assert J.diagmass()==sum(v for (s,t),v in ref.items() if s==t);controls+=3
  names=tuple(sorted({q[a:b] for a in range(n) for b in range(a+1,n+1)}));nu=len(names);sig=F(1,2)
  AA=[{j:F(rng.randrange(1,4)) for j in range(nu) if rng.randrange(4)==0} for i in range(nu)];d=[sum(r.values()) for r in AA]
  K=tuple(tuple(sig*AA[i].get(j,0) for j in range(nu)) for i in range(nu));G=tuple(tuple(F(i==j)/d[i] if d[i] else F(0) for j in range(nu)) for i in range(nu))
  from pretrain_architecture_raw_relation_fit_20261231 import mm,inverse
  T=mm(inverse(tuple(tuple(F(i==j)-x for j,x in enumerate(row)) for i,row in enumerate(mm(K,G)))),K)
  B=Boundary(tuple({names[i]:1/F(x)} if x else {} for i,x in enumerate(d)),tuple({k:F(1)} for k in names),T)
  expected=sum(v*B.kernel(s,t) for (s,t),v in ref.items())
  a,b=J.bounds(set(names),sigma=sig);assert a<=expected<=b
  for k in ('direct','fold_left','fold_right','auto'):
   z=J.hit(B,tensor_mode=k);assert z['hit']==expected,(case,single,k,z,expected);controls+=1
  pc=J.tensor.parent_credit(B)['parent_hit']
  for p in range(n):
   for q1 in range(p+1,n+1):
    e=sum(x*y*W.get((u,v),0)*B.kernel(s,t) for (a,u),l in L.items() if p<=a<u<=q1 for (v,b),r in R.items() if p<=v<b<=q1 for s,x in l.items() for t,y in r.items())
    assert pc[p][q1]==e,(case,p,q1,pc[p][q1],e)
    controls+=1
  assert J.probability(expected,1,0,0)+J.probability(expected,0,1,1)==1;controls+=1
p=MarkPolicy((3,4,5),(1,8),2,{0:1,4:0},False);assert MarkPolicy.read(p.wire()).wire()==p.wire()
print('nested mark controls PASS',controls,'actual policy bytes',len(p.wire()))

