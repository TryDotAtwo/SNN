from structural_precision import *
from itertools import combinations
import random,json

def all_assign(D):return product(*D)
def direct_score(p,a):
 x=F(1)
 for f in p.price:x*=f.at(a)
 if not x:return None
 for doc in p.docs:
  def step(i):
   if i==doc.final:return [F(1)]
   return [e.factor.at(a)*z for e in doc.edges if e.a==i for z in step(e.b)]
  x*=sum(step(0))
 return x
def brute(p):
 best=None
 for a in all_assign(p.domains):
  v=direct_score(p,a)
  if v is not None and (best is None or v>best):best=v
 return best

def typed(rng,det):
 # Finite structural/precision layout variable b selects state type (2 or 3
 # codes); gate and two local weights choose transitions. Binary proper raw
 # readout. No edges between distinct state types. Wire charge corresponds
 # to actual declared simple codec, widths selected by structure.
 D=((0,1),(0,1,2),(0,1),(0,1),(0,1,2))
 def wire(a):
  b,g=a[:2]
  return b"SP1"+bytes([b,g])+bytes(a[2:])+bytes(b+int(g>0))
 cp= factor(D,(0,1),lambda b,g:F(2)**(-8*(len(wire((b,g,0,0,0)))) ))
 # Hard structural constraint (declared byte cap derived from wire choices)
 minc=len(wire((0,0,0,0,0)));maxc=len(wire((1,1,0,0,0)))
 cap=rng.choice([minc,maxc]);hard=factor(D,(0,1),lambda b,g:int(len(wire((b,g,0,0,0)))<=cap))
 docs=[]
 for dd in range(2):
  T=rng.randrange(1,5);x=[rng.randrange(2)for _ in range(T)];y=[rng.randrange(2)for _ in range(T)]
  A={};n=1
  for t in range(T+1):
   for b in range(2):
    for s in range(b+2):A[t,b,s]=n;n+=1
  end=n;edges=[]
  for b in range(2):edges.append(Edge(0,A[0,b,0],factor(D,(0,),lambda z,b=b:int(z==b))))
  for t in range(T):
   j=2+x[t]
   for b in range(2):
    for s in range(b+2):
     for u in range(b+2):
      # Scope derived by actual local event operator (only selected weight).
      def fun(l,g,w,v,b=b,s=s,u=u,t=t):
       if l!=b:return 0
       target=(s+g+w+x[t])%(b+2)
       p1=F(1+((s+v+g)%3),4);p=p1 if y[t] else 1-p1
       if det:return p if u==target else 0
       return p*(F(3,4)if u==target else F(1,4)/(b+1))
      edges.append(Edge(A[t,b,s],A[t+1,b,u],factor(D,(0,1,j,4),fun)))
  for b in range(2):
   for s in range(b+2):edges.append(Edge(A[T,b,s],end,factor(D,(0,),lambda z,b=b:int(z==b))))
  docs.append(Doc(end,tuple(edges)))
 p=Problem(D,docs,[cp,hard],det)
 for a in all_assign(D):
  v=p.value(cp,a);assert v==F(2)**(-8*len(wire(a)))
 return p

def main():
 rng=random.Random(20261231);C=Counter()
 for det in (True,False):
  for k in range(14):
   p=typed(rng,det);truth=brute(p)
   assert truth is not None
   for a in all_assign(p.domains):
    assert p.eval(a)==direct_score(p,a);C["native_replay"]+=1
   old=None
   for S in ((),(0,),(0,1),(0,1,2),(0,1,2,3),tuple(range(p.n))):
    w=p.relaxed(S,Work());assert w["upper"]>=truth and(old is None or w["upper"]<=old);old=w["upper"];C["monotone_bound"]+=1
    if w["upper"]:
     j=project_join(p.domains,w["relations"],range(p.n),Work())
     if j is not None:
      a=tuple(j.get(i,w["fixed"].get(i,d[0]))for i,d in enumerate(p.domains))
      assert p.eval(a)==w["upper"];C["consensus"]+=1
   assert old==truth
   s=p.solve(adaptive_direct=False);assert s["complete"]and s["lower"]==s["upper"]==truth;C["refinement_global"]+=1
   s=p.solve();assert s["complete"]and s["lower"]==truth;C["adaptive_global"]+=1
   s=p.solve(max_refinements=0,adaptive_direct=False)
   assert s["lower"]<=truth<=s["upper"];C["cutoff"]+=1
   s=p.solve(max_replay_units=0,max_join_units=1,max_refinements=0,adaptive_direct=False)
   assert s["upper"]>=truth and (s["lower"] is None or s["lower"]<=truth);C["resource_gap"]+=1
 # Generic finite factor elimination, exact path joint arithmetic.
 for _ in range(100):
  D=tuple(tuple(range(rng.randrange(2,4)))for i in range(rng.randrange(2,6)))
  fs=[]
  for j in range(rng.randrange(1,8)):
   sc=tuple(sorted(rng.sample(range(len(D)),rng.randrange(1,min(3,len(D))+1))))
   fs.append(factor(D,sc,lambda *x:F(rng.randrange(0,5),4)))
  def val(a):return prod((f.at(a)for f in fs),start=F(1))
  a,v,m=eliminate(D,fs,Work());assert v==val(a)==max(map(val,all_assign(D)));C["VE"]+=1
 # Conflict cut exact optimality against all subsets, arbitrary scope/domain.
 for _ in range(160):
  D=tuple(tuple(range(rng.randrange(2,4)))for i in range(rng.randrange(2,6)))
  R=[]
  for k in range(rng.randrange(2,6)):
   sc=tuple(sorted(rng.sample(range(len(D)),rng.randrange(1,min(3,len(D))+1))))
   z=list(product(*(D[i]for i in sc)));r=tuple(rng.sample(z,rng.randrange(1,len(z)+1)));R.append(Relation(sc,r))
  if project_join(D,R,range(len(D)),Work())is not None:continue
  s,h=minimum_refinement(D,R,(),Work())
  assert s and project_join(D,R,s,Work())is None
  opt=None
  for n in range(len(D)+1):
   for x in combinations(range(len(D)),n):
    if project_join(D,R,x,Work())is None:
     z=(prod(len(D[i])for i in x),len(x),x)
     if opt is None or z<opt:opt=z
  assert (prod(len(D[i])for i in s),len(s),tuple(sorted(s)))==opt;C["min_refine"]+=1
 # Full positive multi-path marginal, Viterbi is strictly lower, sum
 # relaxation too high until the shared variable is restored.
 D=((0,1),)
 a=factor(D,(0,),lambda z:F(3 if z==0 else 1,4));b=factor(D,(0,),lambda z:F(1 if z==0 else 3,4))
 p=Problem(D,[Doc(1,(Edge(0,1,a),Edge(0,1,b)))],deterministic=False)
 assert p.eval((0,))==p.eval((1,))==1 and p.relaxed((),Work())["upper"]==F(3,2)
 s=p.solve(adaptive_direct=False);assert s["complete"]and s["lower"]==1 and s["trace"][0]["restore"]==(0,);C["stochastic_sum"]+=1
 # Scaling control: many independent local variables and one shared
 # structural coordinate conflict. Exact closure with 3 profiles instead
 # of the full 2^N assignments. Not a corpus/speed/generalization claim.
 N=24;D=((0,1),)*N;edges=[]
 for i in range(1,N):
  edges.append(Edge(len(edges),len(edges)+1,factor(D,(i,),lambda x:F(3 if x else 1,4))))
 for y in (0,1):edges.append(Edge(len(edges),len(edges)+1,factor(D,(0,),lambda x,y=y:F(3 if x==y else 1,4))))
 # Fixed architecture+parameters exactly N packed bits and declared tag.
 wire=4+(N+7)//8
 p=Problem(D,[Doc(len(edges),tuple(edges))],[Factor.make((),{():F(2)**(-8*wire)})])
 s=p.solve(adaptive_direct=False);truth=F(3,4)**N*F(1,4)*F(2)**(-8*wire)
 assert s["complete"]and s["lower"]==truth and s["trace"][0]["restore"]==(0,)
 assert s["ledger"]["profiles"]==3
 stats={"scaling":dict(vars=N,full_assignments=2**N,profiles=s["ledger"]["profiles"],projection_rows=s["ledger"]["projection_rows"],replays=s["ledger"]["concrete_replays"],profile_units=s["profile_units"],join_units=s["join_units"],ve_units=s["ve_units"],paid_score=str(truth))}
 # Quantizer exact clamped integer preimage, including signed negative
 # shifts, tie-even, endpoint saturation, q outside range.
 for shift in range(-3,5):
  for lo,hi in [(-3,3),(-7,0),(0,4),(2,2),(-9,-2)]:
   for q in range(lo-1,hi+2):
    v=preimage(q,shift,lo,hi)
    for z in range(-65,66):
     assert within(z,v)==(quantized(z,shift,lo,hi)==q);C["quantizer"]+=1
 for _ in range(500):
  h=rng.randrange(-10,11);target=rng.randrange(-7,8);den=rng.randrange(1,17);shift=rng.randrange(-2,6)
  U=tuple(range(-3,den+2));V=tuple(range(-9,10));got=blend_allowed(h,target,den,shift,-7,7,U,V)
  ref={u:tuple(v for v in V if quantized((den-u)*h+u*v,shift,-7,7)==target)for u in U}
  assert got=={k:v for k,v in ref.items()if v};C["blend"]+=1
 # Fixed lifted trace independent of free layout enumeration. State
 # transition constraints and proper binary score compiled locally, then
 # exact path-conditioned joint parameter optimum.
 D=((0,1,2),(-2,-1,0,1,2),(0,1))
 h=[0,1,1,2,2];inp=[1,0,1,0];want=[1,0,1,1]
 # struct defines precision, weight changes accumulator, gate chooses copy.
 ev=[]
 for i in range(len(inp)):
  def fun(prec,w,g,i=i):
   t=h[i]if g==0 else quantized((h[i]+w*inp[i])*(1<<prec),prec,-7,7)
   p=F(3 if int(t>0)==want[i] else 1,4)
   return t==h[i+1],p
  ev.append(((0,1,2),fun))
 price=[factor(D,(0,2),lambda p,g:F(2)**(-8*(4+p+g)))]
 z=path_constraints(D,ev,price)
 a,v,_=eliminate(D,z["score"],Work());assert v>0
 hard=lambda a:prod((f.at(a)for f in z["hard"]),start=F(1))
 sc=lambda a:prod((f.at(a)for f in z["score"]),start=F(1))
 assert hard(a)>0 and v==sc(a)==max(sc(a)for a in all_assign(D));C["path_synthesis"]+=1
 # Signed bound extrema sharp for actual finite independent weight domains.
 for _ in range(200):
  D=tuple(tuple(sorted(set(rng.randrange(-5,6)for j in range(4))))for i in range(4));c=[rng.randrange(-6,7)for i in D];b=rng.randrange(-5,6)
  fixed={rng.randrange(4):0}
  i=next(iter(fixed));fixed[i]=D[i][0]
  a=affine_bound(D,c,b,fixed);w=[b+sum(x*y for x,y in zip(z,c))for z in all_assign(D)if z[i]==fixed[i]]
  assert a==(min(w),max(w));C["affine"]+=1
 print(json.dumps({"checks":dict(C),"stats":stats},sort_keys=True))
if __name__=="__main__":main()
