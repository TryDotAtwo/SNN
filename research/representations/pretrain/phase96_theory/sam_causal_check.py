from sam_causal import *
from itertools import product
from time import perf_counter
import json
t0=perf_counter();checks=clones=0
def brute(raw,w,m,r,K):
 E=[e for e in range(len(w),m+1)if raw[e-len(w):e]==w]
 return len(E),sum(min(K-r+1,m+1-e)for e in E)
def test(w,K=4,D=3):
 global checks,clones
 S=SuffixSAM(K,max(K+3,D+1),D)
 for x in w:
  S.append(x);raw=bytes(S.raw);t=len(raw);S.tree.verify()
  assert S.tree.N[S.tree.root].count==t
  for l in range(1,min(S.L,t)+1):assert S.suffix(l)==S.find(raw[-l:]);checks+=1
  # Endpos classes and actual predecessor groups for all distinct
  # substrings in this small prefix (not merely used snapshots).
  for i in range(t):
   for j in range(i+1,t+1):
    v=S.find(raw[i:j]);u=raw[i:j];assert v
    assert S.count(v)==sum(raw[k-len(u):k]==u for k in range(len(u),t+1));checks+=1
    for a in set(raw):
     z=S.preceding(v,len(u)).get(a,0)
     cnt=sum(raw[k-len(u)-1:k]==bytes((a,))+u for k in range(len(u)+1,t+1))
     assert (S.count(z)if z else 0)==cnt;checks+=1
  for l in range(min(K,t+1)):
   p=raw[t-l:t];m=t-l;r=l+1;A=S.all_base(l);C=S.all_context1(l)
   for c in range(4):
    u=p+bytes((c,));assert A.get(c,(0,0))==brute(raw,u,m,r,K);checks+=1
    if m:
     for a in range(4):
      assert C.get(c,{}).get(a,(0,0))==brute(raw,bytes((a,))+u,m,r,K);checks+=1
    for d in range(1,4):
     J=brute(raw,raw[m-d:m]+u,m,r,K)if m>=d else (0,0)
     assert S.match_long(l,d,c)==J;checks+=1
  D0=S.denom_context1()
  for a in range(4):assert D0.get(a,0)==brute(raw,bytes((a,)),t-1,1,K)[1];checks+=1
  for d in range(1,4):
   v=brute(raw,raw[-d:],t-1,1,K)[1]if t>=d else 0
   assert S.denom_long(d)==v;checks+=1
 clones+=S.me.count["sam_clones"];return S
for w in product(range(2),repeat=6):test(bytes(w))
for w in (b"\x00\x01\x02\x01\x00\x02\x01",b"\x01\x00\x00\x00\x00\x02",b"\x00"*9):test(w)
# Exact length-specific PPM admission, including cap drops and clones,
# compare independent raw forward-context dictionary implementation.
pc=0;pd=0
for w in product(range(2),repeat=6):
 for lim in (3,5,12,100):
  M=PPMIndex(4,8,3,lim);P=PlainPPM(3,lim)
  for c in w:
   assert M.contexts()==P.contexts(M.raw)
   assert M.law(c)==P.law(M.raw,c);pc+=1
   P.observe(M.raw,c);M.append(c)
   assert (M.used,M.dropped)==(P.used,P.dropped)
   assert M.contexts()==P.contexts(M.raw);pc+=1
  pd+=M.dropped
# Actual KAT/MKA kernel ABI: overlapping positive directional heads,
# d1 absent class, raw d2/d3 contexts and uniform base intervals.
heads=(Head(1,4096),Head(1,17,((0,3),(1,256)),((2,3),(3,256))),Head(2,13),Head(3,7))
w=bytes((0,1,0,2,1,0,2,0,1,3,0,0,1,2,2,1,0,3,0,1))
me=Meter();A=Memory(16,5,1000,heads,me);B=Memory(16,5,1000,heads,indexed=False);O=Observer(A,15,1);Q=Observer(B,15,1);oc=0
for c in w:
 assert A.logical()==B.logical() and A.denom()==B.denom()
 for age in range(min(A.K,len(A.raw)+1)):
  assert A.weighted_all(age)==B.weighted_all(age);oc+=1
 assert O.weights()==Q.weights();p=O.observe(c);q=Q.observe(c)
 assert p==q and (O.A,O.T,O.P)==(Q.A,Q.T,Q.P);oc+=1
assert A.P is not None
# Named index refusal mid-append must drop partial structure and
# reconstruct original PPM law using retained raw exactly once.
F0=Memory(4,3,40,heads,Meter({"sam_states":4}));F1=Memory(4,3,40,heads,indexed=False);V=Observer(F0,15,1);U=Observer(F1,15,1);fc=0
for c in w[:12]:
 assert V.weights()==U.weights()
 assert V.observe(c)==U.observe(c)
 assert F0.raw==F1.raw and F0.logical()==F1.logical();fc+=1
assert F0.P is None and F0.reason=="sam_states" and F0.me.count["index_fallbacks"]==1
# Named structural counts on a fixed constructed long prefix only,
# no timing/quality claim about actual natural text.
import random
rng=random.Random(20261231);W=bytes(rng.randrange(32)for _ in range(4096));M=PPMIndex(16,17,5,1000000)
for c in W:M.append(c)
n=len(W);st=len(M.S);ed=sum(len(s.go)for s in M.S);tokens=len(M.tree.N)-1
assert st<=2*n-1 and ed<=3*n-4 and tokens==2*st
trie=1+len({W[i:j]for i in range(n)for j in range(i+1,min(n,i+17)+1)})
# Proposed native records: state36B (8 u32 and two uint8 flags
# padded), edge12B, AVL token24B, raw bytes; not Python RSS.
native=36*st+12*ed+24*tokens+n
print(json.dumps(dict(core_checks=checks,clones=clones,ppm_checks=pc,logical_drops=pd,online_multi_checks=oc,fallback_checks=fc,online_counts=dict(me.count),long_states=st,long_edges=ed,long_tokens=tokens,long_trie_nodes=trie,native_record_proxy=native,trie_node32_proxy=32*trie,seconds=perf_counter()-t0)))
