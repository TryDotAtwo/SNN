"""Source-only exact interaction controls (no raw corpus)."""
from interaction_birth import *
from random import Random
from itertools import product,combinations
from time import perf_counter
import resource,json

def xor():
 n=256;Y=[];m=[];P=defaultdict(list)
 for a,b in product((0,1),repeat=2):
  for _ in range(n):
   i=len(Y);Y.append(a^b);m.append((1,1))
   if a:P[b'f'].append(i)
   if b:P[b'g'].append(i)
 # Many disjoint, exactly stationary irrelevant supports. All
 # admitted only by actual term fee/weight, no arbitrary feature cap.
 for j in range(100):
  f=b'd'+str(j).encode()
  for y in (0,1)*4:i=len(Y);Y.append(y);m.append((1,1));P[f].append(i)
 D=Data(m,Y,P,7);M=Interaction(b'base',2,(),{})
 assert D.exact_gradient(range(D.N))==(0,0)and all(D.exact_gradient(I)==(0,0)for I in P.values())
 J=join_for(D,M);K=[]
 for f,g in J.pairs():
  I=J.intersect(f,g)
  if J.possible(f,g,I):K.append((f,g))
 assert K==[(b'f',b'g')],K
 X,R,A=search(D,M,masks=(8,));assert A['complete']and sign(R)>0 and list(X.terms)[0][2]==8
 Z,Q,B=search(D,M);assert B['complete']and sign(Q)>0
 # Full exact brute over all genuine masks and all signed 3-bit
 # relative odds; irrelevant pairs provably excluded by join.
 best=Counter();n0=len(M.wire());checks=0
 for h in MASKS:
  key=(b'f',b'g',h);I=active_rows(D,*key);P0=Profile(D,I)
  for t in range(-7,8):
   w=(0,t);V=M.edit(key,w);q=addfee(P0.raw(w),len(V.wire())-n0)
   if sign(subbag(q,best))>0:best=q
   checks+=1
 assert sign(subbag(Q,best))==0
 I=J.intersect(b'f',b'g');u,meta=pair_bound(D,M,b'f',b'g',I,14)
 assert meta['raw_upper']<=n # OR cancellation: support includes
 # three cells plus outside distractors depending on mask; exact
 # stationary dual cancels via one opposite residual cell.
 assert Interaction.read(Z.wire(),M.base,2).wire()==Z.wire()
 return dict(all_main_gradients_exact_zero=True,irrelevant_features=100,join=J.metadata(),paid_pairs=len(K),conjunction_gain=A['paid_gain'],truth_best_gain=B['paid_gain'],actual_best_mask=list(Z.terms)[0][2],old_bytes=len(M.wire()),new_bytes=len(Z.wire()),exhaustive_mask_weights=checks,OR_raw_upper=str(meta['raw_upper']),OR_support_upper=meta['support'],all_truth_result=B)

def join_control():
 r=Random(43);n=0
 for t in range(50):
  P={str(i).encode():tuple(j for j in range(40)if r.randrange(4)==0)for i in range(30)};W=[r.randrange(6)for j in range(40)];T={f:r.randrange(-2,15)for f in P};J=Join(P,W,T);A={(f,g)for f,g in J.pairs()if J.possible(f,g,J.intersect(f,g))}
  ref={(f,g)for f,g in combinations(sorted(P),2)if (T[f]<0 or sum(W[i]for i in set(P[f])&set(P[g]))>T[f])and(T[g]<0 or sum(W[i]for i in set(P[f])&set(P[g]))>T[g])};assert A==ref;n+=len(ref)
 return dict(trials=50,exact_positive_candidate_sets=n)

def boxes():
 C=3;m=[];Y=[];P={b'x':[],b'y':[]}
 M=Interaction(b'B',C,(b'x',),{});key=(b'x',b'y',8);fee=len(M.edit(key,(0,0,3)).wire())-len(M.wire());n0=1
 while F(72,37)**n0<=2**(8*fee):n0*=2
 for a,b in product((0,1),repeat=2):
  for j in range(n0):
   i=len(Y);Y.append((a+b)%3);m.append((2,3,4))
   if a:P[b'x'].append(i)
   if b:P[b'y'].append(i)
 D=Data(m,Y,P,3);M=Interaction(b'B',C,(b'x',),{});key=(b'x',b'y',8);I=active_rows(D,*key);upper,meta=pair_bound(D,M,b'x',b'y',tuple(sorted(set(P[b'x'])&set(P[b'y']))),8);X,R,J=exact_box(D,M,key,I,upper,node_cap=10000);assert J['complete']
 assert sign(R)>0
 P0=Profile(D,I);best=Counter();check=0
 for w in product(range(4),repeat=C):
  if min(w):continue
  Z=M.edit(key,w);A=addfee(P0.raw(w),len(Z.wire())-len(M.wire()))
  if sign(subbag(A,best))>0:best=A
  check+=1
 assert sign(subbag(R,best))==0
 # Every interval upper independent products and actual row payload.
 rng=Random(4);n=0
 for _ in range(40):
  L=tuple(rng.randrange(4)for y in range(C));U=tuple(rng.randrange(l,4)for l in L);B=P0.upper(L,U);fee=box_min_row(L,U,3,C)
  for w in product(*(range(l,u+1)for l,u in zip(L,U))):
   assert sign(subbag(B,P0.raw(w)))>=0
   if min(w)<max(w):assert fee<=len(canon(w)[1])
   n+=1
 # Actual dictionary vs inline deletion price and roundtrip.
 Z=M.edit((b'x',b'y',8),(0,1,0)).edit((b'x',b'z',6),(0,0,1))
 for k,w in Z.terms.items():
  Q=Z.edit(k,(0,0,0));assert len(Z.wire())-len(Q.wire())>=global_term_fee(Q);assert exact_birth_fee(Q,k)<=len(Z.wire())-len(Q.wire())
 assert Interaction.read(Z.wire(),M.base,C,M.basekeys).wire()==Z.wire()
 return dict(exact_row_candidates=check,box_bound_checks=n,optimizer=J,paid_gain=list(map(str,loginterval(R))),codec_bytes=len(Z.wire()))

def shared():
 D0=7;M=Interaction(b'base',2,(),{});f=b'long_'+b'x'*64;g=b'u';h=b'v';k=(f,g,8);j=(f,h,8);w=(D0,0)
 A=M.edit(k,w);B=M.edit(j,w);X=A.edit(j,w);fee=len(X.wire())-len(M.wire());one=min(exact_birth_fee(M,k),exact_birth_fee(M,j));r=F(2**(D0+1),1+2**D0)
 lo=0;hi=1
 while r**(2*hi)<=2**(8*fee):hi*=2
 while lo+1<hi:
  n=(lo+hi)//2
  if r**(2*n)>2**(8*fee):hi=n
  else:lo=n
 n=hi;assert r**n<=2**(8*one) # no single conjunction can pay
 P={f:[],g:[],h:[]};Y=[];m=[]
 def group(keys,y,n):
  for _ in range(n):
   i=len(Y);Y.append(y);m.append((1,1))
   for z in keys:P[z].append(i)
 for z in(g,h):group((f,z),0,n);group((z,),1,n)
 group((f,),1,2*n);group((),0,2*n)
 D=Data(m,Y,P,D0);assert D.exact_gradient(range(D.N))==(0,0)and all(D.exact_gradient(I)==(0,0)for I in P.values())
 Z,R,S=search(D,M,masks=(8,));assert S['complete']and not Z.terms
 Q=Counter()
 for key in (k,j):Q.update(Profile(D,active_rows(D,*key)).raw(w))
 R=addfee(Q,fee);assert sign(R)>0
 upper,T,J=joint_screen(D,M,masks=(8,));assert J['complete']and upper>0 and upper>=loginterval(R)[1];assert set(J['closure']['dictionary_offer'])=={k,j}
 # Exact maxclosure vs all subsets in the actual 2-term proxy.
 W={('term',k):F(10),('term',j):F(10),('key',f):F(-15)};deps={('term',k):[('key',f)],('term',j):[('key',f)]};v,S,L=maxclosure(W,deps);assert v==5 and len(S)==3
 return dict(repeats_derived_from_actual_code=n,all_main_gradients_zero=True,each_single_exact_no_gain=True,old_bytes=len(M.wire()),one_term_min_bytes=one,joint_actual_bytes=len(X.wire()),joint_paid=list(map(str,loginterval(R))),inline_bytes=len(X.mode_wire(0)),dictionary_bytes=len(X.mode_wire(1)),joint_upper=str(upper),closure=J['closure']['closure'])
if __name__=='__main__':
 t=perf_counter();R=dict(xor=xor(),join=join_control(),boxes=boxes(),shared=shared());R['seconds']=perf_counter()-t;R['peak_KiB']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss;print(json.dumps(R,sort_keys=True));open('interaction_birth_checks.json','w').write(json.dumps(R,sort_keys=True)+'\n')

