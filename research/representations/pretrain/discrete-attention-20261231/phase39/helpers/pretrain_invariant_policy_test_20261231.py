from fractions import Fraction as F
from itertools import product
from functools import lru_cache
import random,json
from invariant_policy import *

def alltrees(p):
 @lru_cache(None)
 def trees(m):
  z=[Leaf(r)for r in range(p.M)]
  for f,a in enumerate(p.fmask):
   b=a&m;l=m^b
   if b and l:z.extend(Test(f,x,y)for x in trees(l)for y in trees(b))
  return tuple(z)
 return trees(p.all)

def direct(p,t):
 a=p.assign(t);z=F(1)
 for doc in p.docs:
  v=[F(0)]*(doc.n+1);v[0]=F(1)
  for e in sorted(doc.edges,key=lambda e:e.a):
   q=F(e.c)
   for c,g,n in e.factors:q*=p.rows[a[c]][g]**n
   v[e.b]+=v[e.a]*q
  z*=v[-1]
 return z

def tree_opt(p,cap,base=None):
 best=None
 if base is not None:best=direct(p,Leaf(base))
 for t in alltrees(p):
  w=p.codec.best(t)
  if len(w)<=cap:
   v=direct(p,t)/2**(8*len(w))
   if best is None or v>best:best=v
 return best

def randprob(rng,n=3):
 sig=tuple(range(n));f=[b"feat0",b"feature1"]
 op=[b"op0",b"operation-with-code"]
 row=[(F(1,2),F(1,2)),(F(1,4),F(3,4)),(F(3,4),F(1,4))]
 docs=[]
 for _ in range(rng.randint(1,3)):
  L=rng.randint(2,4);edges=[]
  for i in range(L):
   # one always positive path, sometimes overlapping latent skip.
   edges.append(Edge(i,i+1,F(rng.randint(1,3),4),((rng.randrange(n),rng.randrange(2),1),)))
   if i+2<=L and rng.randrange(2):
    c=rng.randrange(n);a=rng.randrange(2);b=rng.randrange(2)
    edges.append(Edge(i,i+2,F(rng.randint(1,3),4),((c,a,1),(c,b,1),(rng.randrange(n),rng.randrange(2),1))))
  docs.append(Doc(L,tuple(edges)))
 return Problem(sig,f,op,row,docs)

def brute_dag(p,cap,base=None):
 best=p.raw(Leaf(base))if base is not None else None;seen=0
 def rec(seq,ss,deps):
  nonlocal best,seen
  if seq:
   w=encode_ordered(p.codec,seq)
   if len(w)>cap:return
   if deps[-1]==(1<<len(seq))-1:
    x=p.bound(ss[-1],[0])/2**(8*len(w));seen+=1
    if best is None or x>best:best=x
  j=len(seq);used=set(ss)
  for r in range(p.M):
   s=(r,)*p.N
   if s not in used:rec(seq+(Leaf(r),),ss+(s,),deps+(1<<j,))
  for f,m in enumerate(p.fmask):
   for a,b in product(range(j),repeat=2):
    s=tuple((ss[b]if m>>i&1 else ss[a])[i]for i in range(p.N))
    if s not in used:rec(seq+(Test(f,a,b),),ss+(s,),deps+((1<<j)|deps[a]|deps[b],))
 rec((),(),())
 return best,seen

def partials(p):
 # Exhaustively test bound on any partial node of small tree menu.
 def sub(t,m):
  yield Hole(m)
  if isinstance(t,Leaf):yield t
  else:
   r=m&p.fmask[t.f];l=m^r
   for a,b in product(sub(t.a,l),sub(t.b,r)):yield Test(t.f,a,b)
 for t in alltrees(p):
  for u in sub(t,p.all):yield t,u

def main():
 rng=random.Random(20261231);checks=Counter();stats={}
 # True positive arbitrary latent likelihood, full code price, caps and
 # independently enumerated strict-tree benchmarks.
 for k in range(12):
  p=randprob(rng,2+k%3);trees=alltrees(p);ls=sorted({len(p.codec.best(t))for t in trees});cap=ls[len(ls)//2]
  for t in trees:
   d=direct(p,t);assert d==p.raw(t);checks["true_dag"]+=1
   for mode in range(3):assert p.codec.decode(p.codec.encode(t,mode))==t;checks["codec"]+=1
  truth=tree_opt(p,cap)
  s=p.solve(cap,relax_work=0)
  assert s["complete"] and s["score"]==truth;checks["tree_global"]+=1
  s=p.solve(cap,relax_work=100000,max_expanded=2,max_queued=4)
  assert s["score"]<=truth<=s["upper"];checks["tree_cutoff"]+=1
  # Every chosen feasible actual complete tree cannot exceed partial bound
  # when relaxing feature cells independently or by exact components.
  for j,(t,u)in enumerate(partials(p)):
   if j>=len(trees):break
   assert p.codec.lower(u)<=len(p.codec.best(t))
   a=p.assign(u);raw=direct(p,t)
   assert raw<=p.bound(a,[0]) and raw<=p.bound(a,[100000])
   checks["partial_cert"]+=1
  # Exact complete-data lower sign. Use exact power bound from actual counts;
  # old row positive. Compare selected inline minorizer with complete menu.
  old=Leaf(0);C=p.posterior(old);D=lcm(*(x.denominator for r in C for x in r));K=[[int(x*D)for x in r]for r in C];P=sum(map(sum,K))
  if P>40000:continue # testing resource cap, not a fit rule; explicitly refuse
  m=p.structural_minorizer(old,cap,max_power=P)
  if m is not None:
   assert m["power"]==D
   def rawQ(t):
    a=p.assign(t);q=F(1)
    for i,r in enumerate(a):
     for v,n in zip(p.rows[r],K[i]):
      if n:q*=v**n
    return q
   feasible=[t for t in trees if len(p.codec.encode(t,0))<=cap]
   if feasible:
    Q=max(rawQ(t)*F(2)**(-8*D*len(p.codec.encode(t,0)))for t in feasible)
    assert rawQ(m["tree"])*F(2)**(-8*D*m["inline_bytes"])==Q
   true=(direct(p,m["tree"])/direct(p,old)*F(2)**(-8*(len(m["wire"])-len(p.codec.best(old)))))**D
   assert true>=m["lower"];checks["structural_em"]+=1
 # Actual shared DAG complete search on two observed cells; four signatures,
 # independent brute sequence oracle, arbitrary topological orders.
 for k in range(8):
  p=Problem([0,1],[b"feat"],[b"A",b"B"],[(F(1),F(0)),(F(0),F(1))],
   [Doc(1,(Edge(0,1,F(1),((i,rng.randrange(2),80+k),)),Edge(0,1,F(1,64),())))for i in range(2)])
  cap=36+k
  oracle,seen=brute_dag(p,cap)
  z=solve_dag(p,cap,relax_work=1000)
  assert z["complete"] and z["score"]==oracle;checks["dag_global"]+=1;checks["dag_brute_roots"]+=seen
  truth=max(oracle,tree_opt(p,cap))
  y=solve_complete(p,cap,tree_options={"relax_work":1000},dag_options={"relax_work":1000})["best"]
  assert y["complete"]and y["score"]==truth;checks["combined_global"]+=1
  c=solve_dag(p,cap,max_expanded=0,max_queued=1)
  assert c["score"]<=oracle<=c["upper"];checks["dag_cutoff"]+=1
 # Unrestricted programs may contain duplicate signatures and empty FIT
 # branches, even with shared DAG substructures. Quotient must preserve
 # complete observed function and cannot increase actual ordered wire.
 for k in range(250):
  p=randprob(rng,3)
  seq=[]
  for i in range(rng.randint(2,14)):
   if i<2 or rng.randrange(3)==0:seq.append(Leaf(rng.randrange(p.M)))
   else:seq.append(Test(rng.randrange(len(p.fmask)),rng.randrange(i),rng.randrange(i)))
  w=encode_ordered(p.codec,seq);a,_=dag_signature(p,seq);z=quotient_dag(p,seq);b,_=dag_signature(p,z)
  assert a[-1]==b[-1] and len(encode_ordered(p.codec,z))<=len(w)
  assert len(b)==len(set(b));checks["dag_quotient"]+=1
 # Coordinated XOR: no one split helps the true objective even without code;
 # two jointly learned invariant tests, reusable leaf actions, exact price.
 p0=Problem(range(4),[b"bit1",b"bit2"],[b"action-0",b"action-1"],[(F(1,2),F(1,2)),(F(1),F(0)),(F(0),F(1))],[])
 full=Test(0,Test(1,Leaf(1),Leaf(2)),Test(1,Leaf(2),Leaf(1)))
 w=p0.codec.best(full);R=(8*len(w))//4+1
 p=Problem(range(4),p0.codec.features,p0.codec.ops,p0.rows,
  [Doc(1,(Edge(0,1,F(1),((i,i.bit_count()%2,R),)),))for i in range(4)])
 baseline=p.raw(Leaf(0))
 for f in range(2):
  for a,b in product(range(3),repeat=2):assert p.raw(Test(f,Leaf(a),Leaf(b)))<=baseline;checks["single_split_xor"]+=1
 cap=len(w)
 z=p.solve(cap,baseline=0,relax_work=100000)
 assert z["complete"] and z["score"]>baseline and p.raw(z["tree"])==1
 stats["xor"]={"wire_bytes":len(z["wire"]),"R":R,"paid_ratio":str(z["score"]/baseline),"tree_nodes":len(list(walk(z["tree"]))),"expanded":z["expanded"]}
 # Feasibility and resource refusal are separate from zero objective.
 p=Problem([0],[b"f"],[b"A",b"B"],[(F(1),F(0)),(F(0),F(1))],[Doc(1,())])
 z=p.solve(100,max_queued=0);assert z["wire"] is None and not z["complete"];checks["zero_cutoff"]+=1

 # A resource/semantic feasibility contract can distinguish empirical
 # duplicate signatures: unseen feature cell must choose row1. Ordinary
 # exact solver automatically disables empty-branch/duplicate quotients.
 p=Problem([0],[b"f"],[b"A",b"B"],[(F(1),F(0)),(F(0),F(1))],
   [Doc(1,(Edge(0,1,F(1),((0,0,1),)),Edge(0,1,F(1,2**128),())))])
 target=Test(0,Leaf(0),Leaf(1))
 def unseen(t):
  while isinstance(t,Test):t=t.b
  return t.row
 def ft(t,w):return unseen(t)==1 and w[4]==0 # mode is part of resource contract
 cap=len(p.codec.encode(target,0));z=p.solve(cap,feasible=ft)
 assert z["complete"] and z["tree"] is not None and unseen(z["tree"])==1 and z["wire"][4]==0 and p.raw(z["tree"],True)==1+F(1,2**128)
 # For same full empirical signature root equals Leaf0, quotient would lose
 # the unseen requirement. The no-quotient DAG fallback retains it.
 seq=(Leaf(0),Leaf(1),Test(0,0,1));w=encode_ordered(p.codec,seq)
 assert dag_signature(p,seq)[0][-1]==dag_signature(p,seq)[0][0]
 def fd(s,w):return unseen(p.codec.decode(w))==1
 z=solve_dag(p,len(w),feasible=fd)
 assert z["complete"]and z["wire"] is not None and unseen(p.codec.decode(z["wire"]))==1
 assert p.raw(p.codec.decode(z["wire"]),True)==1+F(1,2**128);checks["resource_quotient_fallback"]+=2

 print(json.dumps({"checks":dict(checks),"stats":stats},sort_keys=True))
if __name__=="__main__":main()
