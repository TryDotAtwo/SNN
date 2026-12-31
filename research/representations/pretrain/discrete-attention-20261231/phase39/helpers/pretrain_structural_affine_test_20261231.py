from structural_precision import *
from structural_affine import *
import random,json
from itertools import product
def concrete(D,c,b,a):return b+sum(c.get(i,0)*x for i,x in enumerate(a))
def lift(z,a,c,b):
 s=b;v=[s]
 for i in z["order"]:s+=c[i]*a[i];v.append(s)
 return tuple(a)+tuple(v)
def mass(fs,a):return prod((f.at(a)for f in fs),start=F(1))
def main():
 rng=random.Random(20261231);C=Counter()
 for _ in range(220):
  D=tuple(tuple(sorted(set(rng.randrange(-4,5)for _ in range(4))))for i in range(rng.randrange(1,6)))
  co={i:rng.randrange(-5,6)for i in range(len(D))};b=rng.randrange(-8,9);s=rng.randrange(-2,5);q=rng.randrange(-5,6)
  I=preimage(q,s,-4,4);z=affine_chain(D,co,b,I)
  ref=[a for a in product(*D)if within(concrete(D,co,b,a),I)]
  assert z["status"]==("ok"if ref else "empty")
  if z["status"]=="ok":
   for a in product(*D):
    w=lift(z,a,co,b);legal=all(x in d for x,d in zip(w,z["domains"]))and mass(z["factors"],w)>0
    assert legal==within(concrete(D,co,b,a),I);C["all_assign"]+=1
   # All auxiliary domains and rows are globally live for this one relation.
   live={i:set()for i in range(len(D),len(z["domains"]))}
   for a in ref:
    w=lift(z,a,co,b)
    for i in live:live[i].add(w[i])
   assert all(live[i]==set(z["domains"][i])for i in live);C["live_chain"]+=1
   C.update(m["kind"]for m in z["stats"]["steps"])
  C["random_constraint"]+=1
 # Joint multiple constraints on SAME weight variables. Each arithmetic
 # chain's auxiliary sums are unique, no multiplicity or independent weights.
 for k in range(32):
  D=tuple(tuple(range(-2,3))for _ in range(3));a={i:rng.randrange(-4,5)for i in range(3)};b={i:rng.randrange(-4,5)for i in range(3)}
  I=(rng.randrange(-5,0),rng.randrange(0,6));J=(rng.randrange(-4,1),rng.randrange(1,5))
  A=affine_chain(D,a,0,I)
  if A["status"]=="empty":continue
  B=affine_chain(A["domains"],b,1,J)
  if B["status"]=="empty":continue
  fs=A["factors"]+B["factors"]+tuple(factor(D,(i,),lambda x:F(abs(x)+1,4))for i in range(3))
  ass,v,meta=eliminate(B["domains"],fs,Work())
  vals=[prod((F(abs(x)+1,4)for x in w),start=F(1)) for w in product(*D)if within(concrete(D,a,0,w),I)and within(concrete(D,b,1,w),J)]
  assert v==max(vals,default=0)
  if v:assert within(concrete(D,a,0,ass),I)and within(concrete(D,b,1,ass),J) and mass(fs,ass)==v
  C["joint_VE"]+=1
 # Genuine compact relation control: 24 native 15-value weight cells,
 # target accumulator equal0, arbitrary signed small coefficients.
 # All legal assignments counted exactly by chain and independent polynomial
 # convolution; no 15^24 enumeration.
 N=24;D=(tuple(range(-7,8)),)*N;co={i:(1+i%3)*(-1 if i%2 else 1)for i in range(N)}
 z=affine_chain(D,co,0,(0,0),max_units=10_000_000,max_logical_cells=1_000_000,max_dense_bytes=100_000)
 assert z["status"]=="ok"
 counts={0:1}
 for f in z["factors"]:
  d=defaultdict(int)
  for (p,x,s),w in f.entries:d[s]+=counts.get(p,0)
  counts=d
 independent={0:1}
 for i in range(N):
  d=defaultdict(int)
  for s,n in independent.items():
   for x in D[i]:d[s+co[i]*x]+=n
  independent=d
 assert counts=={0:independent[0]} and len(counts)==1
 kinds=Counter(x["kind"]for x in z["stats"]["steps"]);assert kinds["bitset"]>0
 stats={k:v for k,v in z["stats"].items()if k!="steps"};stats.update(vars=N,full_assignments=15**N,valid_assignments=counts[0],representations=dict(kinds),native_order=z["order"])
 # True impossible congruence vs resource deferral.
 z=affine_chain(((0,1),)*4,{i:2 for i in range(4)},0,(1,1));assert z["status"]=="empty";C["gcd_impossible"]+=1
 assert affine_chain(D,co,0,(0,0),max_units=0)["status"]=="deferred"
 assert affine_chain(D,co,0,(0,0),max_logical_cells=0)["status"]=="deferred";C["resource_defer"]+=2
 print(json.dumps({"checks":dict(C),"compact_relation":stats},sort_keys=True))
if __name__=="__main__":main()
