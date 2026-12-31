"""Data-only raw-byte run front: propose transition-coherent splits by a Brown merge hierarchy,
select a single segmentation via complete dictionary + integrated unigram symbol-sequence length.
This is a proposal heuristic; downstream code must separately pay the selected raw likelihood model.
"""
from tz_brown import byte_classes
from collections import Counter
from math import lgamma,log,fsum
import numpy as np
def vint(x):
 a=bytearray()
 while x>=128:a.append(128|x&127);x>>=7
 a.append(x);return bytes(a)
def frontwire(S):
 one=bytes(sorted(S));bitmap=sum(1<<x for x in S).to_bytes(32,'little')
 return min((b'F'+vint(len(one))+one,b'B'+bitmap),key=lambda z:(len(z),z))
def split(d,S):
 if not d:return []
 k=np.fromiter((1 if i in S else 0 for i in range(256)),dtype=np.int8);q=k[np.frombuffer(d,dtype=np.uint8)];p=np.flatnonzero(q[1:]!=q[:-1])+1;idx=np.r_[0,p,len(d)]
 return [(int(i),d[i:j]) for i,j in zip(idx[:-1],idx[1:])]
def lengths(C,lcache):
 n=sum(C.values());v=len(C)
 for i in set(C.values()):
  if i not in lcache:lcache[i]=lgamma(i+.5)-lgamma(.5)
 code=8*(len(vint(v))+sum(len(vint(len(k)))+len(k) for k in C))
 ln=lgamma(n+v/2)-lgamma(v/2)-fsum(lcache[int(c)] for c in C.values())
 return code*log(2)+ln
def learn(docs):
 alph,nodes,_=byte_classes(docs);A=set(alph);masks=set()
 for node in nodes:
  S=frozenset(node);other=frozenset(A-S)
  if not S or not other:continue
  # Same training run boundaries; assign known bytes compactly, all unseen go to 0.
  masks.add(min((S,other),key=lambda s:(len(frontwire(s)),frontwire(s))))
 best=None;candidates=[];lc={}
 for S in sorted(masks,key=lambda a:(len(a),tuple(sorted(a)))):
  C=Counter()
  for d in docs:
   C.update(s for _,s in split(d,S))
  val=lengths(C,lc)+len(frontwire(S))*8*log(2);k=(val,len(frontwire(S)),frontwire(S))
  if best is None or k<best[0]:best=(k,S)
  candidates.append([val,sum(C.values()),len(C),len(frontwire(S))])
 S=best[1];return S,dict(proposed=len(masks),selected_bytes=len(frontwire(S)),selected_hex=frontwire(S).hex(),raw_token_proxy_nats=best[0][0],alphabet=len(alph),n_runs=sum(len(split(d,S)) for d in docs),minimum_proxy_check=min(v[0] for v in candidates))
