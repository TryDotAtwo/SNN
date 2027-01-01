"""BRM1: conventional source-only two-layer tied byte LSTM, optional
Grave--Joulin--Usunier continuous cache. No corpus fetch or unseen reader
in fitter. Source split and complete actual weights, physical CP, fixed
causal doc resets, FP numerical law/optimization (not certified).
"""
import argparse,hashlib,json,math,os,resource,struct,time
from pathlib import Path
START=time.monotonic()
V=256;BOS=256;LAYERS=2;H=struct.Struct("<IBQdd")
HEADER=4+H.size
class Refused(RuntimeError):pass
def sec(end):
 x=end-time.monotonic()
 if x<=0:raise Refused("source/evaluation deadline")
 return x
def sha(b):return hashlib.sha256(b).hexdigest()
def atomic(p,b):
 p=Path(p);q=p.with_name(p.name+".tmp")
 with q.open("wb")as f:f.write(b);f.flush();os.fsync(f.fileno())
 os.replace(q,p)
def report(p,x):atomic(p,(json.dumps(x,indent=2,allow_nan=False)+"\n").encode())
def cap_as(n):
 if type(n)is not int or n<1:raise ValueError("actual positive AS bytes")
 soft,hard=resource.getrlimit(resource.RLIMIT_AS);v=min([n]+[z for z in (soft,hard)if z!=resource.RLIM_INFINITY])
 resource.setrlimit(resource.RLIMIT_AS,(v,hard));return v
def usage():
 z=resource.getrusage(resource.RUSAGE_SELF);return {"peak_rss_kib":z.ru_maxrss,"user_seconds":z.ru_utime,"system_seconds":z.ru_stime}
def proper_cache(k,theta,lam):
 if type(k)is not int or not 0<=k<1<<64 or not math.isfinite(theta)or theta<0 or not math.isfinite(lam)or not 0<=lam<1:raise ValueError("proper cache interpolation")
 if (k==0 or lam==0)and not(k==0 and theta==0 and lam==0):raise ValueError("canonical no-cache checkpoint")
 return k,theta,lam
def parameters(d):return 16*d*d+273*d+256
def size(d):return HEADER+2*parameters(d)
def width(cap):
 if type(cap)is not int or cap<size(1):raise Refused("physical cap cannot hold even minimal two-layer byte LSTM")
 a,b=1,2
 while b<1<<32 and size(b)<=cap:a,b=b,b*2
 b=min(b,1<<32)
 while b-a>1:
  m=(a+b)//2
  if size(m)<=cap:a=m
  else:b=m
 return a
def header(cp):
 if cp[:4]!=b"BRM1"or len(cp)<HEADER:raise ValueError("BRM1")
 d,L,k,t,l=H.unpack_from(cp,4)
 if not d or L!=LAYERS or len(cp)!=size(d):raise ValueError("actual BRM1 physical extent")
 proper_cache(k,t,l);return d,k,t,l

def new_model(d):
 import torch
 from torch import nn
 from torch.nn import functional as F
 class Net(nn.Module):
  def __init__(self):
   super().__init__();self.d=d
   self.embedding=nn.Embedding(V+1,d)
   self.recurrent=nn.LSTM(d,d,LAYERS,batch_first=True)
   self.bias=nn.Parameter(torch.zeros(V))
   # Standard variance-scaled tied lookup; LSTM uses actual PyTorch
   # initialization, plain two-layer contract, no architecture sweep.
   with torch.no_grad():nn.init.normal_(self.embedding.weight,mean=0.,std=1/math.sqrt(d))
  def hidden(self,x,state=None):return self.recurrent(self.embedding(x),state)
  def logits(self,h):return F.linear(h,self.embedding.weight[:V],self.bias)
  def forward(self,x,state=None):
   h,s=self.hidden(x,state);return self.logits(h),s
 return Net()

def encode(M,k=0,theta=0.,lam=0.):
 import numpy as np
 proper_cache(k,theta,lam);A=[b"BRM1"+H.pack(M.d,LAYERS,k,theta,lam)]
 for name,v in sorted(M.state_dict().items()):
  a=v.detach().cpu().numpy().astype("<f2")
  if not np.isfinite(a).all():raise Refused("nonfinite deployed fp16 weight")
  A.append(a.tobytes())
 z=b"".join(A)
 if len(z)!=size(M.d):raise AssertionError("actual portable parameter count")
 return z

def decode(cp):
 import numpy as np,torch
 d,k,t,l=header(cp);M=new_model(d);p=HEADER;S={}
 for name,v in sorted(M.state_dict().items()):
  n=v.numel();a=np.frombuffer(cp,dtype="<f2",count=n,offset=p).astype(np.float32).reshape(tuple(v.shape));p+=2*n
  if not np.isfinite(a).all():raise ValueError("nonfinite frozen tensor")
  S[name]=torch.from_numpy(a)
 if p!=len(cp):raise ValueError("BRM1 payload")
 M.load_state_dict(S);M.eval();return M,(k,t,l)

def source(raw_path,meta_path):
 raw=Path(raw_path).read_bytes();m=json.loads(Path(meta_path).read_text());s=sha(raw);O=tuple(m["offsets"])
 if s!=m.get("sha256",m.get("sha"))or "sha256"in m and "sha"in m and m["sha256"]!=m["sha"]or not raw or len(O)<2 or O[0]or O[-1]!=len(raw)or any(type(x)is not int for x in O)or any(a>b for a,b in zip(O,O[1:])):raise ValueError("actual source SHA/framing")
 if m.get("bytes",len(raw))!=len(raw)or m.get("docs",len(O)-1)!=len(O)-1:raise ValueError("actual source extent")
 D=tuple(sha(memoryview(raw)[a:b])for a,b in zip(O,O[1:]))
 if "document_sha256"in m and tuple(m["document_sha256"])!=D:raise ValueError("actual source document SHA extent")
 return raw,O,D,s

def split_docs(O,D,limit,salt):
 # Complete source groups by exact document hash, before any split-model
 # weights. Deterministic source hash ranking, no size-based target choice.
 # Stop at first group that cannot fit declared whole-document panel.
 from collections import defaultdict
 by=defaultdict(list)
 for j,h in enumerate(D):
  if O[j+1]>O[j]:by[h].append(j)
 order=sorted(by,key=lambda h:sha((salt+h).encode()))
 C=[];n=0;total=O[-1]
 for h in order:
  z=sum(O[j+1]-O[j]for j in by[h])
  if n+z>limit or n+z>=total:break
  C.extend(by[h]);n+=z
 S=set(C);A=tuple(j for j in range(len(D))if j not in S and O[j+1]>O[j]);return A,tuple(sorted(C)),n

def epoch_order(ids,D,seed,e):
 prefix=struct.pack("<QQ",seed,e)
 return sorted(ids,key=lambda j:sha(prefix+bytes.fromhex(D[j])+j.to_bytes(max(1,(j.bit_length()+7)//8),"little")))

def train_epoch(M,opt,raw,O,D,ids,seed,e,batch,unroll,end,progress):
 import numpy as np,torch
 from torch.nn import functional as F
 M.train();Q=epoch_order(ids,D,seed,e);pos=0;lanes=[None]*min(batch,len(Q));state=None;X=np.frombuffer(raw,dtype=np.uint8)
 loss=0.;targets=steps=inputs=0
 while pos<len(Q)or any(v is not None for v in lanes):
  sec(end);reset=[]
  for i,v in enumerate(lanes):
   if v is None and pos<len(Q):lanes[i]=(Q[pos],0);pos+=1;reset.append(i)
  L=[0 if v is None else min(unroll,O[v[0]+1]-O[v[0]]-v[1])for v in lanes]
  T=max(L)
  if T<=0:break
  x=np.full((len(lanes),T),BOS,dtype=np.int64);y=np.full((len(lanes),T),-100,dtype=np.int64)
  for i,v in enumerate(lanes):
   if v is None:continue
   j,p=v;a=O[j]+p;n=L[i];x[i,0]=BOS if p==0 else int(X[a-1]);x[i,1:n]=X[a:a+n-1];y[i,:n]=X[a:a+n]
  if state is not None:
   # Detach at truncation, not reset active documents. Newly assigned
   # lane reset only at its actual complete-document boundary.
   for z in state:
    if reset:z[:,reset,:]=0.
  opt.zero_grad(set_to_none=True);z,next_state=M(torch.from_numpy(x),state)
  n=sum(L);v=F.cross_entropy(z.reshape(-1,V),torch.from_numpy(y).reshape(-1),ignore_index=-100,reduction="sum")
  if not bool(torch.isfinite(v)):raise Refused("nonfinite recurrent training loss")
  (v/n).backward();opt.step()
  state=tuple(h.detach()for h in next_state)
  for i,v0 in enumerate(lanes):
   if v0 is None:continue
   j,p=v0;p+=L[i];lanes[i]=None if p==O[j+1]-O[j]else(j,p)
  loss+=float(v.detach())/math.log(2);targets+=n;inputs+=len(lanes)*T;steps+=1
  progress["targets"]+=n;progress["padded_inputs"]+=len(lanes)*T;progress["steps"]+=1
 if targets!=sum(O[j+1]-O[j]for j in ids):raise AssertionError("every source byte exactly once per completed epoch")
 return {"epoch":e,"targets":targets,"padded_model_inputs":inputs,"steps":steps,"online_NLL_bits_FP":loss,"online_bpb_FP":loss/targets}

def fit_epochs(d,raw,O,D,ids,seed,epochs,batch,unroll,end,commit):
 import torch
 torch.manual_seed(seed);M=new_model(d);opt=torch.optim.AdamW(M.parameters())
 history=[];progress={"targets":0,"padded_inputs":0,"steps":0};cp=None;status="complete";start=time.monotonic()
 try:
  e=1
  while not epochs or e<=epochs:
   sec(end);t=time.monotonic();z=train_epoch(M,opt,raw,O,D,ids,seed,e,batch,unroll,end,progress)
   b=encode(M);z["seconds_including_encode"]=time.monotonic()-t
   # All weights for this whole epoch have actual finite deployed bits.
   # Do not select a partial epoch with omitted source positions.
   if commit is not None:commit(b,z,progress)
   cp=b;history.append(z);e+=1
 except (Refused,MemoryError)as er:status="partial: "+type(er).__name__+": "+str(er)
 except RuntimeError as er:
  if "out of memory"not in str(er).lower()and "alloc"not in str(er).lower():raise
  status="partial: recurrent allocation refused"
 return cp,{"status":status,"completed_epochs":len(history),"epochs":history,"actual_exposure":progress,"seconds":time.monotonic()-start,"optimizer":"PyTorch AdamW default, mean raw-byte CE, state retained/detached across actual truncation"}

# Cache scoring, shared by calibration and actual deployment. No target
# enters its own donor set. Log-space FP implements the mathematical
# positive interpolation, not an exact rational/certified result.
def pair_named(m,k,d,lanes=1):
 # Explicit planned tensor payload upper proxy: float64 query/key, dot,
 # scaled scores, cumulative/flip temporaries; boolean causal/match
 # masks and integer index vectors. Torch allocator/internal work extra.
 return 8*(m*d+k*d+8*m*k+(4+lanes)*m+2*k)+3*m*k
def block_choice(request,K,d,workspace,lanes=1):
 # Maximum admitted requested block under monotonically increasing
 # named matrix proxy. Scalar log-space same-law fallback at no fit.
 a,b=0,request+1
 while b-a>1:
  m=(a+b)//2
  if pair_named(m,K+m,d,lanes)<=workspace:a=m
  else:b=m
 return a
def lsum(a,b):
 if a==-math.inf:return b
 if b==-math.inf:return a
 m=max(a,b);return m+math.log1p(math.exp(min(a,b)-m))

def scalar_cache(Q,keys,yq,yk,past,offers,base,end):
 import torch
 out={}
 for K,theta in offers:
  a=[]
  for i in range(len(Q)):
   sec(end);t=past+i
   if t==0:a.append(float(base[i]));continue
   den=num=-math.inf;q=Q[i].to(torch.float64);c=int(yq[i])
   for j in range(max(0,t-K),t):
    sec(end);v=0. if theta==0 else theta*float(torch.dot(q,keys[j].to(torch.float64)))
    den=lsum(den,v)
    if int(yk[j])==c:num=lsum(num,v)
   a.append(num-den)
  out[K,theta]=torch.tensor(a,dtype=torch.float64)
 return out

def dense_cache(Q,keys,yq,yk,past,offers,base):
 import torch
 m,k=len(Q),len(keys);T=torch.arange(past,past+m,dtype=torch.long);J=torch.arange(k,dtype=torch.long)
 legal=J[None,:]<T[:,None];match=yk[None,:]==yq[:,None]
 D=Q.to(torch.float64)@keys.to(torch.float64).T if any(t for K,t in offers)else None
 out={}
 for theta in sorted({t for K,t in offers}):
  A=torch.zeros((m,k),dtype=torch.float64)if theta==0 else D*theta
  A.masked_fill_(~legal,-torch.inf)
  den=torch.logcumsumexp(A.flip((1,)),dim=1).flip((1,))
  A.masked_fill_(~match,-torch.inf)
  num=torch.logcumsumexp(A.flip((1,)),dim=1).flip((1,))
  for K,t in offers:
   if t!=theta:continue
   j=torch.clamp(T-K,min=0)[:,None]
   v=num.gather(1,j)[:,0]-den.gather(1,j)[:,0]
   out[K,t]=torch.where(T==0,base,v)
 return out

def cache_logs(Q,keys,yq,yk,past,offers,base,workspace,end,stats):
 sec(end)
 if not offers:return {}
 if pair_named(len(Q),len(keys),Q.shape[-1],len(offers))<=workspace:
  try:
   q=dense_cache(Q,keys,yq,yk,past,offers,base);stats["dense_blocks"]+=1
   stats["dense_pair_records"]+=len(Q)*len(keys);stats["dense_named_peak"]=max(stats["dense_named_peak"],pair_named(len(Q),len(keys),Q.shape[-1],len(offers)));return q
  except MemoryError:stats["dense_refusals"]+=1
  except RuntimeError as e:
   if "alloc"not in str(e).lower()and "out of memory"not in str(e).lower():raise
   stats["dense_refusals"]+=1
 stats["scalar_blocks"]+=1
 stats["scalar_pair_records"]+=sum(sum(min(K,past+i)for i in range(len(Q)))for K,t in offers)
 return scalar_cache(Q,keys,yq,yk,past,offers,base,end)

def mix_log(base,cached,lam):
 import torch
 if not lam:return base
 return torch.logaddexp(base+math.log1p(-lam),cached+math.log(lam))

def input_hidden(M,X,p,e,last,state):
 import numpy as np,torch
 x=np.empty((1,e-p),dtype=np.int64);x[0,0]=last;x[0,1:]=X[p:e-1]
 y=torch.from_numpy(X[p:e].astype(np.int64))
 h,S=M.hidden(torch.from_numpy(x),state);h=h[0]
 z=M.logits(h).to(torch.float64)
 if not bool(torch.isfinite(z).all())or not bool(torch.isfinite(h).all()):raise Refused("nonfinite recurrent law")
 base=z.gather(1,y[:,None])[:,0]-torch.logsumexp(z,dim=1)
 return h,y,base,S,int(X[e-1])

def counter():
 from collections import defaultdict
 return defaultdict(int)

class Reader:
 """Frozen recurrent/continuous-cache observer. view() vectorizes
 teacher observations with a strict j<t mask, retains actual hidden
 state across every block and ring of last K hidden/label pairs. The
 separate online API has no access to future symbols. FP law status.
 """
 def __init__(self,cp,block,workspace,deadline):
  if type(block)is not int or block<1 or type(workspace)is not int or workspace<0:raise ValueError("actual reader resources")
  self.M,(self.K,self.theta,self.lam)=decode(cp);self.d=self.M.d;self.block=block;self.workspace=workspace;self.end=deadline;self.stat=counter();self.reset()
 def reset(self):
  import torch
  self.state=None;self.last=BOS;self.H=torch.empty((0,self.d),dtype=torch.float32);self.Y=torch.empty((0,),dtype=torch.long);self.preview=None
 def retain(self,H,Y):
  if self.K:
   a=H[-self.K:].clone();b=Y[-self.K:].clone();self.H,self.Y=a,b
   self.stat["retained_cache_peak"]=max(self.stat["retained_cache_peak"],len(self.Y)*(4*self.d+8))
 def append(self,h,y):
  import torch
  if self.K:self.retain(torch.cat((self.H,h),dim=0),torch.cat((self.Y,y)))
 def view(self,raw,a,s,b):
  import numpy as np,torch
  X=np.frombuffer(raw,dtype=np.uint8);self.reset()
  with torch.inference_mode():
   p=a
   while p<b:
    sec(self.end);request=min(self.block,b-p)
    # Prefill updates the causal recurrent state and cache only, never
    # performs an unnecessary target-cache lookup for unscored bytes.
    if p<s:request=min(request,s-p)
    q=block_choice(request,len(self.Y),self.d,self.workspace)if self.K and p>=s else request
    # Same-law scalar fallback at no matrix row fit, no donor truncation.
    m=q if q else 1;e=p+m
    h,Y,base,S,last=input_hidden(self.M,X,p,e,self.last,self.state)
    if self.K:
     K=torch.cat((self.H,h),0);V0=torch.cat((self.Y,Y))
     if p>=s:
      z=cache_logs(h,K,Y,V0,len(self.Y),((self.K,self.theta),),base,self.workspace,self.end,self.stat)[self.K,self.theta];logp=mix_log(base,z,self.lam)
     self.retain(K,V0)
    elif p>=s:logp=base
    self.state=S;self.last=last;self.stat["model_calls"]+=1;self.stat["model_inputs"]+=m
    if p>=s:
     if not bool(torch.isfinite(logp).all()):raise Refused("nonfinite recurrent target log law")
     # Known mathematical range log p<=0, numerical FP projection only.
     yield p,(-torch.clamp(logp,max=0.)/math.log(2)).tolist()
    p=e
 def online_cache(self,h):
  import torch
  k=len(self.Y)
  if pair_named(1,k,self.d)<=self.workspace:
   try:
    v=self.H.to(torch.float64)@h.to(torch.float64)*self.theta;den=torch.logsumexp(v,dim=0);q=torch.full((256,),-torch.inf,dtype=torch.float64)
    for c in torch.unique(self.Y):q[c]=torch.logsumexp(v[self.Y==c],dim=0)-den
    return q
   except MemoryError:self.stat["online_dense_refusal"]+=1
   except RuntimeError as e:
    if "alloc"not in str(e).lower()and "out of memory"not in str(e).lower():raise
    self.stat["online_dense_refusal"]+=1
  # Same mathematical cache, stable per-symbol sums, no extra tape or
  # changed capacity. Actual slow work/remaining deadline charged.
  v=[-math.inf]*V;den=-math.inf;q=h.to(torch.float64)
  for j in range(k):
   sec(self.end);a=0. if self.theta==0 else self.theta*float(torch.dot(q,self.H[j].to(torch.float64)));c=int(self.Y[j]);den=lsum(den,a);v[c]=lsum(v[c],a)
  self.stat["online_scalar"]+=1;return torch.tensor([x-den for x in v],dtype=torch.float64)
 def _preview(self):
  import torch
  sec(self.end)
  if self.preview is None:
   with torch.inference_mode():
    x=torch.tensor([[self.last]],dtype=torch.long);h,S=self.M.hidden(x,self.state);h=h[0,0]
    base=torch.log_softmax(self.M.logits(h).to(torch.float64),dim=0)
    z=mix_log(base,self.online_cache(h),self.lam)if self.K and len(self.Y)else base
    if not bool(torch.isfinite(z).all()):raise Refused("nonfinite recurrent full log law")
    self.preview=(h,S,z);self.stat["model_calls"]+=1;self.stat["model_inputs"]+=1
  return self.preview[2]
 def log_law(self):return self._preview().clone()
 def greedy(self):
  import torch
  return int(torch.argmax(self._preview())) # FP numerical mode only
 def observe(self,c):
  import torch
  if type(c)is not int or not 0<=c<256:raise ValueError("observed byte")
  z=self._preview();h,S,_=self.preview
  with torch.inference_mode():self.append(h[None,:],torch.tensor([c],dtype=torch.long))
  self.state=S;self.last=c;self.preview=None;return float(z[c])
 def stats(self):
  return dict(self.stat,route="FP32 LSTM, FP64 log-space continuous-cache law (numerical)",cache_capacity=self.K,theta=self.theta,lambda_=self.lam,read_block=self.block,workspace_named=self.workspace,recurrent_state_payload=LAYERS*2*self.d*4,cache_payload=(4*self.d+8)*self.K)
 def close(self):self.M=None;self.state=self.preview=self.H=self.Y=None

def hidden_ledger(cp,raw,O,ids,block,workspace,end):
 import numpy as np,torch
 M,_=decode(cp);X=np.frombuffer(raw,dtype=np.uint8);N=sum(O[j+1]-O[j]for j in ids);need=N*(4*M.d+16)
 if need>workspace:raise Refused("source calibration hidden ledger named extent")
 A=[]
 with torch.inference_mode():
  for j in ids:
   a,b=O[j:j+2];n=b-a;H0=torch.empty((n,M.d),dtype=torch.float32);Y=torch.empty((n,),dtype=torch.long);B=torch.empty((n,),dtype=torch.float64);state=None;last=BOS
   for p in range(a,b,block):
    sec(end);e=min(b,p+block);h,y,base,state,last=input_hidden(M,X,p,e,last,state)
    H0[p-a:e-a]=h;Y[p-a:e-a]=y;B[p-a:e-a]=base
   A.append((H0,Y,B))
 return A,need

def menus(Kmax,d,unroll):
 if Kmax<1:return (),()
 # Actual retained state capacity tiers, and same prior unroll scale
 # if admissible. Temperature spans uniform cache, weight ratio e^1
 # on full theoretical LSTM dot spread, dyadic ratios until the actual
 # binary64 normal exponential scale, plus conventional unit/scaled dot.
 # Finite proposal, no claim all positive temperatures optimized.
 K={Kmax};a=1
 while a<=Kmax:K.add(a);a*=2
 if unroll<=Kmax:K.add(unroll)
 import sys
 t=1/(2*d);T={0.,1.,1/math.sqrt(d)};limit=-math.log(sys.float_info.min)
 while t*2*d<=limit:T.add(t);t*=2
 return tuple(sorted(K)),tuple(sorted(T))

def lambda_fit(base,q,end):
 # For fixed cache law, exact real log likelihood is concave in lambda.
 # Numeric sign bisection on ordered positive binary64 bit patterns;
 # actual representable evaluated candidates, no cert of FP optimum.
 import numpy as np
 delta=q-base;n=len(delta);best=(0.,0.)
 pos=delta>=0;neg=~pos
 # Stable derivative without subtracting two tiny posterior sums near
 # zero. Positive and negative ratios use reciprocal exponents <=1.
 ep=np.exp(-delta[pos]);dp=-np.expm1(-delta[pos]);dn=np.expm1(delta[neg])
 def val(u):
  if u==0:return 0.,0.
  with np.errstate(over="ignore",under="ignore",divide="ignore",invalid="ignore"):
   z=np.logaddexp(math.log1p(-u),math.log(u)+delta)
   # log1p(lambda*(q/p-1)) avoids artificial gain for exactly equal
   # rows and cancellation for moderate finite ratios.
   regular=delta<=math.log(np.finfo(np.float64).max/2)
   z[regular]=np.log1p(u*np.expm1(delta[regular]))
   g=float(np.sum(dp/(u+(1-u)*ep),dtype=np.float64)+np.sum(dn/(1+u*dn),dtype=np.float64))
  return float(np.sum(z,dtype=np.float64)),g
 def asbits(x):return struct.unpack("<Q",struct.pack("<d",x))[0]
 def real(x):return struct.unpack("<d",struct.pack("<Q",x))[0]
 a,b=0,asbits(math.nextafter(1.,0.))
 while b-a>1:
  sec(end);m=(a+b)//2;x=real(m);v,g=val(x)
  if math.isfinite(v)and (v,-x)>(best[0],-best[1]):best=v,x
  if g>0:a=m
  else:b=m
 for j in (a,b):
  x=real(j);v,_=val(x)
  if math.isfinite(v)and (v,-x)>(best[0],-best[1]):best=v,x
 return best[0]/math.log(2),best[1]

def calibrate(split_cp,raw,O,ids,depth,unroll,block,cache_bytes,workspace,end):
 import numpy as np
 t=time.monotonic();Kmax=min(max((b-a-1 for a,b in zip(O,O[1:])),default=0),cache_bytes//(4*depth+8))
 Ks,Ts=menus(Kmax,depth,unroll);offers=tuple((k,theta)for theta in Ts for k in Ks);stats=counter();best=(0.,0,0.,0.);completed=[];status="complete finite menu"
 R={"status":"cache unavailable","Kmax":Kmax,"offered":len(offers),"completed":0,"selected":best}
 if not offers:return R
 try:
  A,live=hidden_ledger(split_cp,raw,O,ids,block,workspace,end);N=sum(len(Y)for H0,Y,B in A);base=np.concatenate([B.numpy()for H0,Y,B in A]);live+=8*N
  # q columns stored groupwise; reserve explicit named vector work for
  # interpolation (delta/log mix/posterior), then largest dense block
  # if one lane fits, otherwise at least minimum dense then scalar.
  lwork=11*8*N+3*N;room=workspace-live-lwork;unit=8*N
  if room<unit:raise Refused("calibration candidate target column cap")
  want=pair_named(block,Kmax+block,depth);small=pair_named(1,Kmax+1,depth)
  reserve=want if room-unit>=want else small if room-unit>=small else 0
  lanes=max(1,min(len(offers),(room-reserve)//unit))
  baseNLL=-float(base.sum(dtype=np.float64))/math.log(2)
  R.update(panel_targets=N,panel_base_NLL_bits_FP=baseNLL,ledger_named=live,group_lanes=lanes,scalar_lambda_named=lwork)
  for low in range(0,len(offers),lanes):
   sec(end);G=offers[low:low+lanes];Q=np.empty((len(G),N),dtype=np.float64);scratch=room-Q.nbytes;at=0;K0=max(k for k,t0 in G)
   for H0,Y,B in A:
    p=0;n=len(Y)
    while p<n:
     sec(end);r=min(p,K0);request=min(block,n-p);m=block_choice(request,r,depth,scratch,len(G));m=m if m else 1;e=p+m
     q=cache_logs(H0[p:e],H0[p-r:e],Y[p:e],Y[p-r:e],r,G,B[p:e],scratch,end,stats)
     for i,k in enumerate(G):Q[i,at+p:at+e]=q[k].numpy()
     p=e
    at+=n
   if at!=N:raise AssertionError("calibration target extent")
   for r,(k,theta)in enumerate(G):
    gain,lam=lambda_fit(base,Q[r],end);v=(gain,k,theta,lam)
    completed.append({"K":k,"theta":theta,"lambda":lam,"gain_bits_FP":gain})
    if (v[0],-v[1],-v[2],-v[3])>(best[0],-best[1],-best[2],-best[3]):best=v
   del Q
 except (Refused,MemoryError)as e:status="resource partial: "+type(e).__name__+": "+str(e)
 except RuntimeError as e:
  if "alloc"not in str(e).lower()and "out of memory"not in str(e).lower():raise
  status="resource partial: calibration allocation refused"
 R.update(status=status,completed=len(completed),unresolved=len(offers)-len(completed),candidates=completed,selected=best,cache_stats=dict(stats),seconds=time.monotonic()-t)
 return R

def fit(a):
 cap=cap_as(a.as_limit);deadline=START+a.seconds;fit_end=START+a.fit_seconds
 if not all(math.isfinite(x)for x in (a.seconds,a.fit_seconds))or not 0<a.fit_seconds<=a.seconds or min(a.batch,a.unroll,a.threads,a.eval_block)<1 or a.max_epochs<0 or min(a.workspace_bytes,a.cache_bytes,a.calibration_bytes,a.seed)<0 or a.seed>=1<<63:raise ValueError("actual source comparison contract")
 import torch
 torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
 raw,O,D,s=source(a.raw,a.metadata);N=len(raw);seed=a.seed;d=width(a.cp_cap);ids=tuple(j for j in range(len(D))if O[j+1]>O[j])
 p=str(a.out);paths=[Path(p+x)for x in (".bin",".partial.json",".json")]
 if any(x.exists()for x in paths):raise ValueError("new report prefix required")
 R={"scope":"actual raw source two-layer tied byte LSTM, from scratch, fixed physical FP16 cap, optional out-of-split continuous cache selection; numerical FP, no unseen data",
 "source":{"sha256":s,"bytes":N,"docs":len(D)},"source_doc_hashes":D,"seed":seed,"width":d,"layers":LAYERS,"params":parameters(d),"cp_cap":a.cp_cap,
 "source_protocol":{"batch":a.batch,"unroll":a.unroll,"threads":a.threads,"max_epochs":None if not a.max_epochs else a.max_epochs,"epoch_stop":"actual source wall; last complete CP, discarded partial work exposed"if not a.max_epochs else"declared finite epoch cap and wall","eval_block":a.eval_block,"cache_bytes":a.cache_bytes,"calibration_bytes":a.calibration_bytes,"workspace_bytes":a.workspace_bytes},
 "actual_AS_limit":cap,"seconds_contract":a.seconds,"fit_seconds_contract":a.fit_seconds}
 def commit(cp,row,pr):
  if len(cp)>a.cp_cap:raise AssertionError("physical checkpoint cap")
  atomic(p+".bin",cp);report(p+".partial.json",dict(row,cp_sha256=sha(cp),cp_bytes=len(cp),source_sha256=s,elapsed=time.monotonic()-START,actual_exposure=dict(pr)))
 full,info=fit_epochs(d,raw,O,D,ids,seed,a.max_epochs,a.batch,a.unroll,fit_end,commit);R["full_fit"]=info
 if full is None:
  R.update(status="no complete full-source epoch, non-admitted",all_in_seconds=time.monotonic()-START,**usage());report(p+".json",R);return R
 final=full;C={"status":"not requested","selected":[0.,0,0.,0.]}
 if a.calibration_bytes and a.cache_bytes:
  t=time.monotonic();train,val,Nval=split_docs(O,D,a.calibration_bytes,"BRM1:"+str(seed))
  C={"status":"no complete independent panel fits","panel_bytes":Nval,"panel_docs":len(val),"split_seconds":time.monotonic()-t,"selected":[0.,0,0.,0.]}
  if val and train:
   # An independently refit split model with same architecture, seed,
   # optimizer and ACTUAL completed full-source epoch count; full model
   # already trained on all source. Cache choice cannot affect either
   # gradient fit, so no redundant second full refit needed.
   try:
    sec(deadline)
    sc,si=fit_epochs(d,raw,O,D,train,seed,info["completed_epochs"],a.batch,a.unroll,deadline,None);C["split_fit"]=si
    if sc is not None and si["completed_epochs"]==info["completed_epochs"]:
     z=calibrate(sc,raw,O,val,d,a.unroll,a.eval_block,a.cache_bytes,a.workspace_bytes,deadline);C.update(z)
     gain,K,theta,lam=z["selected"]
     if lam:
      # Actual frozen full FP16 weight bytes retained verbatim, only
      # physical cache header changes. Same predictor choice learned
      # using the independent split; no claim identical split/full gain.
      final=b"BRM1"+H.pack(d,LAYERS,K,theta,lam)+full[HEADER:];header(final)
    else:C["status"]="split refit incomplete; independent calibration not admitted"
   except (Refused,MemoryError)as e:C["status"]="cache calibration resource refusal: "+str(e)
 R["calibration"]=C
 # Actual portable decoder/re-encoder confirmation once for selected model.
 d0,k,t,l=header(final);roundtrip="verified actual selected CP"
 try:
  M0,cache0=decode(final)
  if encode(M0,*cache0)!=final:raise AssertionError("actual frozen BRM1 roundtrip")
  del M0
 except MemoryError:
  final=full;d0,k,t,l=header(final);roundtrip="decoder resource refused; retained complete encoded full-source base, not independently admitted"
 except RuntimeError as e:
  if "alloc"not in str(e).lower()and "out of memory"not in str(e).lower():raise
  final=full;d0,k,t,l=header(final);roundtrip="decoder resource refused; retained complete encoded full-source base, not independently admitted"
 if final!=full:atomic(p+".bin",final)
 R.update(status="full-source frozen complete-epoch CP",roundtrip=roundtrip,cp_sha256=sha(final),cp_bytes=len(final),cache_capacity=k,theta=t,lambda_=l,
  actual_full_source_epochs=info["completed_epochs"],all_in_seconds=time.monotonic()-START,soft_deadline_overrun=max(0,time.monotonic()-deadline),**usage())
 report(p+".json",R);return R

def main():
 p=argparse.ArgumentParser(description=__doc__);S=p.add_subparsers(dest="cmd",required=True);q=S.add_parser("fit")
 for k in ("raw","metadata","out"):q.add_argument("--"+k,required=True)
 for k in ("as-limit","cp-cap","batch","unroll","threads","eval-block","workspace-bytes","seed"):q.add_argument("--"+k,required=True,type=int)
 q.add_argument("--max-epochs",type=int,default=0,help="0: no arbitrary epoch limit; actual wall, last complete epoch only")
 q.add_argument("--seconds",required=True,type=float);q.add_argument("--fit-seconds",type=float)
 q.add_argument("--cache-bytes",type=int,default=0);q.add_argument("--calibration-bytes",type=int,default=0)
 a=p.parse_args()
 if a.fit_seconds is None:
  if a.cache_bytes and a.calibration_bytes:raise ValueError("declare actual split fit/calibration time allocation")
  a.fit_seconds=a.seconds
 if a.cmd=="fit":fit(a)
if __name__=="__main__":main()

