"""FIT-only independent raw-law and resource readback of immutable model wires.
No model edits, no reserve, no normalization API."""
import time,math,json,hashlib,base64,sys
from fractions import Fraction as F
import pretrain_native_shared_normalizer_deploy_20261231 as D
import pretrain_native_shared_normalizer_learner_20261231 as L
import pretrain_native_shared_normalizer_cert_20261231 as C
from gsm_arithmetic_deploy import packbase
class Memo:
 def __init__(self,M):self.M=M;self.cache={};self.calls=0
 def get(self,x):
  self.calls+=1
  if x not in self.cache:self.cache[x]=self.M.get(x)
  return self.cache[x]
 def bytes_proxy(self):
  # Python cache object/keys/results; shared keys may overcount, graph
  # objects/interpreter/storage excluded, no physical allocator claim.
  return sys.getsizeof(self.cache)+sum(sys.getsizeof(a)+sys.getsizeof(b) for a,b in self.cache.items())
def modes(data,w,memo):
 start=time.perf_counter();m=D.Model(w);init=time.perf_counter()-start
 if memo:m.M=[Memo(x) for x in m.M]
 t=time.perf_counter();Y=tuple(m.mode(row[:j]) for row in data.fields for j in data.roles);wall=time.perf_counter()-t
 q=dict(init_s=init,mode_s=wall,total_s=init+wall,invocations=len(Y),cache_calls=sum(x.calls for x in m.M) if memo else None,
  cache_unique=sum(len(x.cache) for x in m.M) if memo else None,cache_proxy_bytes=sum(x.bytes_proxy() for x in m.M) if memo else 0)
 return Y,q
def verify(data,w):
 z=D.Model(w);base=L.ExactBase(data.B);B=lambda x,y:base.row(x,len(x),y)
 F0=data.factors_model(z);raw=sum(L.logfrac(x) for a in F0.values() for x in a);sites=0;firstbad=None
 for i,(d,row) in enumerate(zip(data.raw,data.fields)):
  out=[];p=len(row[0])+1
  for j in data.roles:
   a=z.mode(row[:j])
   if a is not None:
    out.append((p,a));sites+=1
    if a[0]!=row[j] and firstbad is None:firstbad=i
   p+=len(row[j])+1
  assert z.sites(d)==out
 # One fixed first record and first active mismatch for independent
 # exact full raw-vs-base product identity (not fit or selection).
 controls=sorted({0,firstbad if firstbad is not None else 0});checks=0
 for i in controls:
  q=math.prod(F0[j][i] for j in data.roles)
  assert z.evidence(data.raw[i],B)==q;checks+=1
 x=data.fields[0][0]+b';';assert sum(z.next_law(x,B))==1
 free=[0]*4;joint=0;unresolved=0
 for row in data.fields:
  R=[row[0]];ok=True
  for j in data.roles:
   a=z.mode(tuple(R))
   if a is None or a[1]<=128:unresolved+=1;ok=False;break
   y,g=a;R.append(y);free[j-1]+=y==row[j];ok&=y==row[j]
  joint+=ok and len(R)==5
 direct,di=modes(data,w,False);memo,me=modes(data,w,True);assert direct==memo
 return dict(raw_gain=raw,net=raw-len(w)*8*L.LN2,sites_exact=sites,full_law_checks=checks,next_law_normalized=True,
   free_greedy_role_matches=free,free_joint_exact=joint,free_unresolved_rows=unresolved,direct=di,cached=me,
   wire_bytes=len(w),sha=hashlib.sha256(w).hexdigest())
def run(arms,initial_pair,emit_base=False):
 data=L.Data();bw=packbase(data.B,4);assert len(bw)==646618 and hashlib.sha256(bw).hexdigest()=="df0ad6b1fd97118dcac35203f0f302bb30a42b5b44cf5bf5c6444d7fbd3a5dd2"
 result={}
 for name,w in arms.items():result[name]=verify(data,w)
 A,B=[data.factors_model(D.Model(w)) for w in initial_pair]
 a,b=C.exactcmp(A,B,0);same=all(A[j]==B[j] for j in data.roles)
 out=dict(arms=result,initial_shared_vs_strong_independent_exact_factors_equal=same,initial_raw_compare=a,initial_raw_certificate=b,base_sha=hashlib.sha256(bw).hexdigest())
 print(json.dumps(out),flush=True)
 if emit_base:
  s=base64.b64encode(bw).decode()
  for i in range(0,len(s),44000):
   print('B64:'+s[i:i+44000],flush=True)
   # Independent transport handshake, no model/score modification.
   input()
