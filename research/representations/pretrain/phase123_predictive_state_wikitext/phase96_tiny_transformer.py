"""Matched-source conventional byte Transformer control; not claimed architecture optimum."""
from pathlib import Path
import json,math,time,os,hashlib,struct,resource
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
V=256;BOS=256
def available():
 for l in Path('/proc/meminfo').read_text().splitlines():
  if l.startswith('MemAvailable:'):return int(l.split()[1])*1024
 return 0
class Block(nn.Module):
 def __init__(self,d,h):
  super().__init__();self.h=h;self.d=d;self.n1=nn.LayerNorm(d);self.n2=nn.LayerNorm(d);self.qkv=nn.Linear(d,3*d);self.o=nn.Linear(d,d);self.f1=nn.Linear(d,4*d);self.f2=nn.Linear(4*d,d)
 def forward(self,x,cs,sn):
  B,T,d=x.shape;z=self.qkv(self.n1(x)).reshape(B,T,3,self.h,d//self.h).permute(2,0,3,1,4);q,k,v=z.unbind()
  def rot(a):
   e,o=a[...,0::2],a[...,1::2];return torch.stack((e*cs-o*sn,e*sn+o*cs),dim=-1).flatten(-2)
  q,k=rot(q),rot(k);a=F.scaled_dot_product_attention(q,k,v,is_causal=True);x=x+self.o(a.transpose(1,2).reshape(B,T,d));return x+self.f2(F.gelu(self.f1(self.n2(x))))
class Model(nn.Module):
 def __init__(self,d,h,l,T):
  super().__init__();self.d=d;self.h=h;self.l=l;self.T=T;self.emb=nn.Embedding(V+1,d);self.blocks=nn.ModuleList([Block(d,h)for _ in range(l)]);self.norm=nn.LayerNorm(d)
  # Standard RoPE frequencies, fixed deterministic operation (not learned weights).
  inv=10000.**(-torch.arange(0,d//h,2,dtype=torch.float32)/(d//h));pos=torch.arange(T,dtype=torch.float32)[:,None]*inv[None,:]
  self.register_buffer('cs',pos.cos(),persistent=False);self.register_buffer('sn',pos.sin(),persistent=False)
 def forward(self,x):
  a=self.emb(x);T=x.shape[1]
  for b in self.blocks:a=b(a,self.cs[:T],self.sn[:T])
  return F.linear(self.norm(a),self.emb.weight[:V])
def encode(M):
 d={'d':M.d,'heads':M.h,'layers':M.l,'context':M.T,'dtype':'little-endian fp16','vocab':V,'BOS':BOS,'tie_embeddings':True};a=json.dumps(d,separators=(',',':')).encode();z=b'BTM1'+struct.pack('<I',len(a))+a
 for k,x in sorted(M.state_dict().items()):z+=x.detach().cpu().numpy().astype('<f2').tobytes()
 return z
def decode(z):
 assert z[:4]==b'BTM1';n=struct.unpack_from('<I',z,4)[0];d=json.loads(z[8:8+n]);M=Model(d['d'],d['heads'],d['layers'],d['context']);p=8+n;sd={}
 for k,x in sorted(M.state_dict().items()):
  n=x.numel();a=np.frombuffer(z[p:p+2*n],dtype='<f2').astype(np.float32).reshape(tuple(x.shape));p+=2*n;sd[k]=torch.from_numpy(a)
 assert p==len(z);M.load_state_dict(sd);return M
def chunks(raw,off,T):
 out=[]
 for a,b in zip(off,off[1:]):
  x=np.frombuffer(raw[a:b],np.uint8)
  for p in range(0,len(x),T):
   q=min(len(x),p+T);target=x[p:q]
   inp=np.empty(q-p,np.int64);inp[0]=BOS if p==0 else int(x[p-1]);inp[1:]=x[p:q-1]
   out.append((inp,target))
 return out
def batch(data,i,B):
 q=data[i:i+B];T=max(map(lambda x:len(x[0]),q));x=np.full((len(q),T),BOS,np.int64);y=np.full((len(q),T),-100,np.int64);n=0
 for j,(a,b)in enumerate(q):x[j,:len(a)]=a;y[j,:len(b)]=b;n+=len(b)
 return torch.from_numpy(x),torch.from_numpy(y),n
def init(M):
 # Variance-controlled Xavier linear layers; tied embedding dot products start
 # O(1) rather than O(d); no target-based tuning.
 with torch.no_grad():
  nn.init.normal_(M.emb.weight,mean=0.,std=1/math.sqrt(M.d))
  for x in M.modules():
   if isinstance(x,nn.Linear):
    nn.init.xavier_uniform_(x.weight)
    if x.bias is not None:x.bias.zero_()
   elif isinstance(x,nn.LayerNorm):x.weight.fill_(1);x.bias.zero_()
def pilot(M,data,T,h,d,cap):
 full=[x for x in data if len(x[0])==T];assert full
 nc=max(1,len(os.sched_getaffinity(0))-1);threads=[];q=1
 while q<=nc:threads.append(q);q*=2
 if nc not in threads:threads.append(nc)
 out=[];best=None;start=time.monotonic()
 for th in threads:
  torch.set_num_threads(th);B=1;prior=None
  while B<=min(cap,len(full)):
   # independent source workload timing, no discarded update.
   x,y,n=batch(full,0,B);M.zero_grad(set_to_none=True);t=time.monotonic()
   z=M(x);loss=F.cross_entropy(z.reshape(-1,V),y.reshape(-1),reduction='sum');(loss/n).backward();dt=time.monotonic()-t
   rate=n/dt;out.append({'threads':th,'batch':B,'targets':n,'seconds':dt,'rate':rate,'rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
   print('pilot',th,B,rate,flush=True)
   if best is None or rate>best[0]:best=(rate,th,B)
   del x,y,z,loss;M.zero_grad(set_to_none=True)
   # Measured source remaining-time value versus actual pilot cost. Never
   # claim a larger batch cannot be faster; only resource admission.
   if prior is not None and dt>len(data)*T/max(1,best[0]):break
   prior=dt;B*=2
 torch.set_num_threads(best[1]);return best[2],out,time.monotonic()-start
def train():
 t=time.monotonic();src=json.load(open('phase96_tinystories_train_meta.json'));raw=Path('phase96_tinystories_train.raw').read_bytes();assert hashlib.sha256(raw).hexdigest()==src['sha']
 torch.set_num_threads(max(1,len(os.sched_getaffinity(0))-1));torch.set_num_interop_threads(1);seed=int(src['sha'][:16],16)&((1<<63)-1);torch.manual_seed(seed)
 cp=Path('phase96_frozen_context_selected.bin').stat().st_size
 # Conventional two-layer decoder, widest 8-aligned hidden dimension within
 # actual FNG physical checkpoint budget using explicit fp16 serialization.
 # Two layers is declared baseline configuration, not a global optimum.
 lengths=np.diff(src['offsets']);median=int(np.median(lengths));T=1<<(median.bit_length()-1);d=8;choice=None
 while True:
  h=d//8;M=Model(d,h,2,T);n=len(encode(M))
  if n>cp:break
  choice=(d,h,n);d+=8
 assert choice;d,h,n=choice;torch.manual_seed(seed);M=Model(d,h,2,T);init(M);M.train()
 data=chunks(raw,src['offsets'],T);assert sum(len(y)for x,y in data)==len(raw)
 # Conventional AdamW reference defaults; no validation-based hyperparameter tuning.
 opt=torch.optim.AdamW(M.parameters());i=0;exposed=0;loss_sum=0.;history=[]
 # Actual prior source native memory contract and conservative explicit training
 # activation proxy; observed CPU throughput pilot picks threads+batch.
 perseq=4*(2*h*T*T+2*T*d*32);mem=json.load(open('phase79_pg244_ppm_result.json'))['AS_cap'];cap=max(1,min(len(data),min(mem,available())//max(1,perseq)))
 B,pilots,pilot_seconds=pilot(M,data,T,h,d,cap);start=time.monotonic();saved=False
 while i<len(data):
  b=min(B,len(data)-i,max(1,available()//max(1,perseq)));x,y,n=batch(data,i,b);q=time.monotonic();opt.zero_grad(set_to_none=True);z=M(x);loss=F.cross_entropy(z.reshape(-1,V),y.reshape(-1),ignore_index=-100,reduction='sum');(loss/n).backward();opt.step();dt=time.monotonic()-q
  rate=n/dt;exposed+=n;loss_sum+=float(loss.detach());i+=b
  history.append({'batch':b,'targets':n,'seconds':dt,'rate':rate,'total_targets':exposed})
  if len(history)%20==0:print(i,exposed,'loss',loss_sum/exposed/math.log(2),'seconds',time.monotonic()-start,'B',B,flush=True)
  if not saved and 2*exposed>=len(raw):
   torch.save({'model':M.state_dict(),'optimizer':opt.state_dict(),'chunks':i,'exposed':exposed},'phase96_transformer_midtrain.pt');saved=True
  # A source-only progress log, no validation access.
 z=encode(M);assert len(z)<=cp;Path('phase96_transformer_selected.bin').write_bytes(z);assert len(encode(decode(z)))==len(z)
 out={'scope':'conventional two-layer byte Transformer, matched exact source bytes one complete pass, physical fp16 checkpoint budget matched to source discrete FNG1, source-only adaptive batch, no validation','source_bytes':len(raw),'docs':src['docs'],'source_targets_exposed':exposed,'model_bytes':len(z),'discrete_budget_bytes':cp,'params':sum(p.numel()for p in M.parameters()),'width':d,'heads':h,'layers':2,'context':T,'median_story_bytes':median,'train_NLL_bits':loss_sum/math.log(2),'train_bpb_online':loss_sum/math.log(2)/exposed,'seconds':time.monotonic()-start,'all_in_seconds':time.monotonic()-t,'threads':torch.get_num_threads(),'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'prior_stopped_attempt':'slow initial B1 selector, at least45347 targets/66.878s; variance and measured source pilot corrected before any validation','pilot_seconds':pilot_seconds,'pilots':pilots,'optimizer':{'name':'AdamW','defaults':{k:str(v)for k,v in opt.defaults.items()}},'sha':hashlib.sha256(z).hexdigest(),'steps':len(history),'batch_history':history}
 Path('phase96_transformer_train_result.json').write_text(json.dumps(out,indent=2));print({k:v for k,v in out.items()if k!='batch_history'})
if __name__=='__main__':train()
