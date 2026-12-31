"""MNQ1: compact conventional adjacent-tied End-To-End Memory Network.
One joint CPU source model from unannotated LF/TAB stories; no support
facts, task IDs or test answer bank. The FP32 neural network proposes
class probabilities; exact dyadic readout defines the proper byte law.
Paper hyperparameters, adapted all-fact and story-disjoint source protocol.
"""
from dataclasses import dataclass
from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
from time import perf_counter
START=perf_counter()
from math import isfinite,log2
import argparse,json,resource
import numpy as np
import torch
from torch import nn
from torch.nn import functional as TF
from reward_transducer_search import Reader as Codec,uv,blob
from babi_analog_retrieval import (tokens,frame_row,raw_document_rows,raw_docs,
    source_split,RawReader,prediction_lines,Refused)

LF=10
@dataclass(frozen=True)
class Encoded:
 facts:tuple;query:tuple;y:int

class Dictionary:
 def __init__(self,V,A,age,N,horizon):
  self.V=tuple(V);self.A=tuple(A);self.age=age;self.N=N;self.horizon=horizon
  if (self.V!=tuple(sorted(set(self.V))) or self.A!=tuple(sorted(set(self.A)))
     or not self.A or not 0<=age or not 0<N or not 0<horizon
     or any(not isinstance(w,bytes) or b"\n"in w for w in self.V+self.A)
     or any(len(w)+1>horizon for w in self.A)):raise ValueError("MNQ1 dictionary")
  self.ids={w:j+2 for j,w in enumerate(self.V)};self.answer={w:j for j,w in enumerate(self.A)}
  self.aids=tuple(self.ids[w]for w in self.A)
  # Prefix-free complete source words incl LF. Parent indices < child.
  self.C=[{}];self.parents=[-1];self.leaves=[]
  for a in self.A:
   q=0
   for y in a+b"\n":
    n=self.C[q].get(y)
    if n is None:n=len(self.C);self.C[q][y]=n;self.C.append({});self.parents.append(q)
    q=n
   self.leaves.append(q)
 @classmethod
 def fit(cls,R,horizon,deadline):
  V=set();A=set();age=0
  for r in R:
   if perf_counter()>deadline:raise Refused("source dictionary time budget")
   A.add(r.answer);V.update(r.query)
   for s in r.facts:V.update(s)
   age=max(age,len(r.facts))
  V.update(A)
  return cls(sorted(V),sorted(A),age,len(R),horizon)
 def encode(self,Facts,Q,a=None):
  get=self.ids.get
  return Encoded(tuple(tuple(get(w,1)for w in s)for s in Facts),tuple(get(w,1)for w in Q),self.answer.get(a,-1))
 def bank(self,R,deadline):
  out=[]
  for r in R:
   if perf_counter()>deadline:raise Refused("source encoded-bank time budget")
   out.append(self.encode(r.facts,r.query,r.answer))
  return tuple(out)

class Prediction:
 def __init__(self,D,probs):
  self.D=D;P=tuple(float(x).as_integer_ratio()for x in probs)
  if len(P)!=len(D.A)or min((p for p,_ in P),default=-1)<0:raise ValueError("actual FP32 readout")
  # exact normalization of actual nonnegative FP32 output, no assumed sum1.
  den=max(q for _,q in P);self.ticket=tuple(p*(den//q)for p,q in P)
  self.T=sum(self.ticket)
  if not self.T:raise Refused("zero neural readout")
  self.mass=[0]*len(D.C)
  for j,n in zip(D.leaves,self.ticket):self.mass[j]=n
  for j in range(len(self.mass)-1,0,-1):self.mass[D.parents[j]]+=self.mass[j]
  self.q=0;self.scale=1;self.closed=False
 def m(self,q):return self.mass[q]if q>=0 else 0
 def child(self,y):return self.D.C[self.q].get(y,-1)if self.q>=0 else -1
 def numerator(self,y):return self.D.N*self.m(self.child(y))*self.scale*256+self.T
 def law(self):
  if self.closed:raise ValueError("closed answer")
  den=256*(self.D.N*self.m(self.q)*self.scale+self.T)
  return tuple(F(self.numerator(y),den)for y in range(256))
 def greedy_byte(self):
  if self.closed:raise ValueError("closed answer")
  K=self.D.C[self.q]if self.q>=0 else {}
  # Escape gives same positive numerator to every byte; if all class
  # child masses vanish the global lexicographic tie must include byte0.
  if not K or not self.m(self.q):return 0
  return min(K,key=lambda y:(-self.m(K[y]),y))
 def step(self,y):
  if self.closed or type(y)is not int or not 0<=y<256:raise ValueError("answer byte")
  p=F(self.numerator(y),256*(self.D.N*self.m(self.q)*self.scale+self.T))
  self.q=self.child(y);self.scale*=256;self.closed=y==LF;return p
 def raw(self,w):
  if type(w)is not bytes or not w.endswith(b"\n")or b"\n"in w[:-1]:raise ValueError("complete first-LF cylinder")
  j=self.D.answer.get(w[:-1],-1);t=self.ticket[j]if j>=0 else 0
  return F(self.D.N*t,(self.D.N+1)*self.T)+F(1,(self.D.N+1)*256**len(w))
 def generate(self,horizon):
  out=bytearray()
  for _ in range(horizon):
   c=self.greedy_byte();self.step(c);out.append(c)
   if c==LF:return bytes(out),True
  return bytes(out),False

@dataclass
class Batch:
 x:torch.Tensor;q:torch.Tensor;pe:torch.Tensor;qp:torch.Tensor
 age:torch.Tensor;mask:torch.Tensor;y:torch.Tensor

def collate(rows,D,d):
 # Full facts retained; pad only current batch. Learned recency table
 # uses age 1=latest; source-unseen larger age gets zero position bias.
 B=len(rows);M=max(1,max(len(r.facts)for r in rows));J=max(1,max((len(s)for r in rows for s in r.facts),default=0));Q=max(1,max(len(r.query)for r in rows))
 x=np.zeros((B,M,J),np.int64);q=np.zeros((B,Q),np.int64);l=np.zeros((B,M),np.int64);ql=np.zeros(B,np.int64)
 age=np.zeros((B,M),np.int64);mask=np.zeros((B,M),np.bool_);y=np.empty(B,np.int64)
 for i,r in enumerate(rows):
  for j,s in enumerate(r.facts):
   l[i,j]=len(s);x[i,j,:len(s)]=s;mask[i,j]=True
   a=len(r.facts)-j;age[i,j]=a if a<=D.age else 0
  ql[i]=len(r.query);q[i,:len(r.query)]=r.query;y[i]=r.y
 def pe(n,L):
  n=torch.from_numpy(n);j=torch.arange(1,L+1,dtype=torch.float32);k=torch.arange(1,d+1,dtype=torch.float32)/d
  r=j/n.clamp_min(1).unsqueeze(-1)
  v=(1-r).unsqueeze(-1)-(1-2*r).unsqueeze(-1)*k
  return v*(j<=n.unsqueeze(-1)).unsqueeze(-1)
 return Batch(torch.from_numpy(x),torch.from_numpy(q),pe(l,J),pe(ql,Q),torch.from_numpy(age),torch.from_numpy(mask),torch.from_numpy(y))

class MemNet(nn.Module):
 def __init__(self,D,d=50,K=3):
  super().__init__()
  if type(d)is not int or d<1 or type(K)is not int or K<1:raise ValueError("architecture")
  self.D=D;self.d=d;self.K=K;self.horizon=D.horizon
  self.E=nn.ModuleList(nn.Embedding(len(D.V)+2,d,padding_idx=0)for _ in range(K+1))
  self.T=nn.ModuleList(nn.Embedding(D.age+1,d,padding_idx=0)for _ in range(K+1))
  self.register_buffer("aids",torch.tensor(D.aids,dtype=torch.long),persistent=False)
  with torch.no_grad():
   for e in list(self.E)+list(self.T):e.weight.normal_(0,.1);e.weight[0].zero_()
 def forward(self,b,linear=False):
  u=(self.E[0](b.q)*b.qp).sum(-2)
  # Adjacent tying: m^{k+1} = c^k. Reuse actual computed tensor.
  m=(self.E[0](b.x)*b.pe).sum(-2)+self.T[0](b.age)
  valid=b.mask.any(-1,keepdim=True)
  for k in range(self.K):
   c=(self.E[k+1](b.x)*b.pe).sum(-2)+self.T[k+1](b.age)
   s=(m*u.unsqueeze(1)).sum(-1)
   if linear:p=s*b.mask
   else:
    s=s.masked_fill(~b.mask,-torch.inf);s=torch.where(valid,s,torch.zeros_like(s));p=torch.softmax(s,-1)*b.mask
   u=u+(p.unsqueeze(-1)*c).sum(1);m=c
  return u@self.E[-1].weight.index_select(0,self.aids).T
 @torch.no_grad()
 def distributions(self,B):
  self.eval();z=self(collate(B,self.D,self.d),False);p=torch.softmax(z,-1)
  if not torch.isfinite(p).all():raise Refused("nonfinite neural readout")
  return p.cpu().numpy()
 def predict_tokens(self,Facts,Q):return Prediction(self.D,self.distributions((self.D.encode(Facts,Q),))[0])
 def predict(self,prompt):
  R=frame_row(0,prompt,b"\n");return self.predict_tokens(R.facts,R.query)
 def reader(self):return RawReader(self)
 def wire(self):
  D=self.D;out=bytearray(b"MNQ1")
  for n in (self.d,self.K,D.age,D.N,D.horizon,len(D.V)):out+=uv(n)
  for w in D.V:out+=blob(w)
  out+=uv(len(D.A))
  for w in D.A:out+=blob(w)
  for e in list(self.E)+list(self.T):
   a=e.weight.detach().cpu().numpy()
   if not np.isfinite(a).all()or np.any(a[0]!=0):raise Refused("invalid frozen FP32 tensor")
   out+=a.astype("<f4",copy=False).tobytes(order="C")
  return bytes(out)
 @classmethod
 def read(cls,wire):
  R=Codec(wire)
  if R.raw(4)!=b"MNQ1":raise ValueError("MNQ1 CP tag")
  d,K,age,N,horizon,n=(R.uint()for _ in range(6))
  V=tuple(R.word()for _ in range(n));A=tuple(R.word()for _ in range(R.uint()));D=Dictionary(V,A,age,N,horizon)
  if not d or not K or len(wire)-R.i!=4*d*(K+1)*(len(V)+2+age+1):raise ValueError("actual FP32 tensor extent")
  M=cls(D,d,K)
  with torch.no_grad():
   for e in list(M.E)+list(M.T):
    a=np.frombuffer(R.raw(4*e.weight.numel()),dtype="<f4").astype(np.float32,copy=True).reshape(tuple(e.weight.shape))
    if not np.isfinite(a).all()or np.any(a[0]!=0):raise ValueError("frozen FP32 tensor")
    e.weight.copy_(torch.from_numpy(a))
  if R.i!=len(R.b):raise ValueError("CP trailing bytes")
  return M.eval()
class Work:
 def __init__(self,deadline):
  self.end=deadline;self.batches=0;self.rows=0;self.validation_rows=0;self.padded_fact_tokens=0;self.padded_query_tokens=0
 def check(self):
  if perf_counter()>self.end:raise Refused("complete-epoch source wall budget")
 def batch(self,b,validating=False):
  if validating:self.validation_rows+=len(b.y)
  else:self.batches+=1;self.rows+=len(b.y)
  self.padded_fact_tokens+=b.x.numel();self.padded_query_tokens+=b.q.numel()
 def stats(self):
  return dict(batches=self.batches,train_rows_seen=self.rows,validation_rows_seen=self.validation_rows,
    padded_fact_tokens=self.padded_fact_tokens,padded_query_tokens=self.padded_query_tokens)

def prepare(R,V,H,d,K,seed,W):
 D=Dictionary.fit(R,H,W.end);A=D.bank(R,W.end);B=D.bank(V,W.end)
 torch.manual_seed(seed);M=MemNet(D,d,K);W.check()
 return M,A,B
def train_epoch(M,A,g,batch,linear,lr,W):
 M.train()
 ids=torch.randperm(len(A),generator=g).tolist();loss=0.
 for i in range(0,len(A),batch):
  W.check();b=collate(tuple(A[j]for j in ids[i:i+batch]),M.D,M.d);W.batch(b)
  M.zero_grad(set_to_none=True);z=M(b,linear)
  v=TF.cross_entropy(z,b.y,reduction="sum")
  if not torch.isfinite(v):raise Refused("nonfinite FP32 training objective")
  v.backward()
  try:nn.utils.clip_grad_norm_(M.parameters(),40.,error_if_nonfinite=True)
  except RuntimeError as e:raise Refused("nonfinite FP32 gradient")from e
  # Ordinary no-momentum SGD. Direct in-place update avoids importing
  # optional Torch optimizer compilation/cache infrastructure.
  with torch.no_grad():
   for p in M.parameters():
    if p.grad is not None:p.add_(p.grad,alpha=-lr)
  loss+=float(v.detach());W.check()
 return loss/len(A)

@torch.no_grad()
def validate(M,B,V,batch,linear,W):
 M.eval();correct=closed=known=0;ce=lin_ce=raw_bits=0.
 # Use identical shape-1 actual FP32 forward for calibration and deployed
 # prediction. Batch matmul/reduction rounding can otherwise alter a tie.
 for i,one in enumerate(B):
  W.check();b=collate((one,),M.D,M.d);W.batch(b,True)
  soft=M(b,False);p=torch.softmax(soft,-1)
  if not torch.isfinite(p).all():raise Refused("nonfinite recurrent retrieval prediction")
  if one.y>=0:
   known+=1;ce+=float(TF.cross_entropy(soft,b.y,reduction="sum"))
   if linear:
    v=M(b,True);lin_ce+=float(TF.cross_entropy(v,b.y,reduction="sum"))
  P=Prediction(M.D,p.cpu().numpy()[0]);w=V[i].answer+b"\n";v=P.raw(w)
  raw_bits+=log2(v.denominator)-log2(v.numerator)
  raw,ok=P.generate(M.horizon);closed+=ok
  correct+=int(ok and raw==w)
  W.check()
 if not isfinite(ce)or not isfinite(lin_ce)or not isfinite(raw_bits):raise Refused("nonfinite source validation loss")
 return dict(correct=correct,closed=closed,validation_rows=len(B),known_class_rows=known,raw_answer_NLL_bits_FP=raw_bits,
  softmax_known_class_CE_nats=(ce/known if known else None),linear_known_class_CE_nats=(lin_ce/known if known and linear else None))

def fit_memn2n(R,meta,d,K,epochs,batch,seed,cal_deadline,total_deadline,cp_cap=None,validation_stories=None,linear_start=True,progress=None):
 T=perf_counter();A,V=source_split(R,stories=validation_stories);H=meta["horizon"]
 W=Work(cal_deadline);M,TA,VA=prepare(A,V,H,d,K,seed,W)
 g=torch.Generator(device="cpu").manual_seed(seed)
 hist=[];schedule=[];best=None;linear=bool(linear_start);prev=None;soft_epochs=0;refit_complete=False;cal_status="declared epoch menu completed"
 def incumbent(epoch,stat):
  nonlocal best
  z=dict(epoch=epoch,**stat)
  h=(stat["correct"],-stat["raw_answer_NLL_bits_FP"],-epoch)
  if best is None or h>best[0]:
   cp=M.wire();W.check();z.update(cp_bytes=len(cp),admitted=cp_cap is None or len(cp)<=cp_cap)
   if z["admitted"]:
    best=(h,len(schedule),dict(stat),cp,tuple(schedule))
    if progress is not None:progress(cp,dict(selected_epoch=epoch,**stat,cp_bytes=len(cp),full_refit_complete=False))
  hist.append(z)
 try:
  s=validate(M,VA,V,batch,linear,W);prev=s["linear_known_class_CE_nats"];incumbent(0,s)
  if prev is None:linear=False
  for e in range(1,epochs+1):
   W.check();lr=.005 if linear else .01/(2**(soft_epochs//15))
   loss=train_epoch(M,TA,g,batch,linear,lr,W);s=validate(M,VA,V,batch,linear,W)
   schedule.append((linear,lr));s.update(train_CE_nats=loss,linear_train=linear,learning_rate=lr)
   incumbent(e,s)
   if linear:
    v=s["linear_known_class_CE_nats"]
    if v is None or prev is None or not v<prev:linear=False
    prev=v
   else:soft_epochs+=1
 except Refused as e:cal_status="partial declared epoch menu; "+str(e)
 if best is None:raise Refused("no physically admitted fully validated calibration model; "+cal_status)
 _,n,stats,cal_cp,selected_schedule=best
 calibration_time=perf_counter()-T
 # Selected schedule fixed before all-source fit. Reinitialize and fit
 # full source, including former validation words in the source dictionary.
 del M,TA,VA,g
 Q=Work(total_deadline);F0=perf_counter();final=cal_cp;refit_status="all selected epochs refit on full source"
 try:
  M,TR,_=prepare(R,(),H,d,K,seed,Q)
  g=torch.Generator(device="cpu").manual_seed(seed)
  for linear,lr in selected_schedule:train_epoch(M,TR,g,batch,linear,lr,Q)
  cp=M.wire();Q.check()
  if cp_cap is not None and len(cp)>cp_cap:raise Refused("selected full-source actual CP exceeds cap")
  # Decode once to validate actual portable wire.
  M.read(cp);Q.check();final=cp;refit_complete=True
 except Refused as e:refit_status="selected full-source refit refused; exact calibration CP retained: "+str(e)
 report=dict(scope="joint conventional FP32 MemN2N answer-class retrieval, exact positive LF byte readout; conditional answers only, not whole-story LM; no support/task labels",
  source=meta,training_rows=len(A),validation_rows=len(V),validation_story_groups=len({r.group for r in V}),
  validation_contract=("explicit story panel"if validation_stories is not None else "published MemN2N 10% adapted story-disjoint hash split"),
  architecture=dict(embedding=d,hops=K,adjacent_tying=True,position_encoding="paper actual sentence length",facts="all prior narrative facts; unseen ages have zero temporal bias"),
  optimizer=dict(criterion="summed answer-class CE, SGD",batch=batch,epochs_offered=epochs,seed=seed,linear_start=linear_start,
    learning_rate_softmax=.01,anneal_softmax_epochs=15,learning_rate_linear=.005,grad_clip=40,init_stdev=.1,
    selection="maximum complete-source-validation free LF accuracy under the same shape-1 inference; tie lower actual proper answer NLL (FP display), then earliest completed epoch; one seed"),
  actual_calibration_epochs=len(schedule),selected_epochs=n,selected_schedule=selected_schedule,selected_validation=stats,
  calibration_status=cal_status,validation_history=hist,calibration_seconds=calibration_time,calibration_work=W.stats(),
  full_refit_complete=refit_complete,refit_status=refit_status,refit_seconds=perf_counter()-F0,refit_work=Q.stats(),
  cp_bytes=len(final),calibration_cp_bytes=len(cal_cp),cp_sha=sha256(final).hexdigest(),
  torch_version=torch.__version__,threads=torch.get_num_threads(),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 return final,report

def fit_cli(a):
 if not 0<a.seconds or not 0<a.calibration_seconds<=a.seconds or a.epochs<0 or a.batch<1 or a.threads<1 or a.seed<0:raise ValueError("source resource/architecture contract")
 torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
 raw=Path(a.raw).read_bytes();D=json.loads(Path(a.metadata).read_text());O=tuple(D["offsets"])
 expected=D.get("sha256",D.get("sha"))
 if expected is None or sha256(raw).hexdigest()!=expected:raise ValueError("frozen raw source identity")
 if "bytes"in D and int(D["bytes"])!=len(raw)or "docs"in D and int(D["docs"])!=len(O)-1:raise ValueError("raw source metadata extent")
 def admitted():
  total=0
  for i,doc in enumerate(raw_docs(raw,O)):
   if a.byte_cap is not None and total+len(doc)>a.byte_cap or a.story_cap is not None and i>=a.story_cap:return
   total+=len(doc);yield doc
 R,meta=raw_document_rows(admitted());del raw
 prep=perf_counter()-START
 def progress(cp,z):
  Path(a.out+".partial.bin").write_bytes(cp);Path(a.out+".partial.json").write_text(json.dumps(z))
  print(json.dumps(dict(event="strict_source_validation_incumbent",**z)),flush=True)
 cp,z=fit_memn2n(R,meta,a.embedding,a.hops,a.epochs,a.batch,a.seed,START+a.calibration_seconds,START+a.seconds,a.cp_cap,a.validation_stories,not a.no_linear_start,progress)
 Path(a.out+".bin").write_bytes(cp);z.update(source_sha=expected if a.byte_cap is None and a.story_cap is None else None,source_preparation_incl_neural_import_seconds=prep,whole_elapsed_s=perf_counter()-START,
  source_seconds_contract=a.seconds,calibration_seconds_contract=a.calibration_seconds)
 Path(a.out+".json").write_text(json.dumps(z,indent=2));return z

def predict_cli(a):
 if a.threads<1 or a.seconds is not None and a.seconds<0:raise ValueError("inference resource contract")
 torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
 cp=Path(a.cp).read_bytes();M=MemNet.read(cp);setup=perf_counter()-START
 h=M.horizon if a.horizon is None else a.horizon
 if h<1:raise ValueError("generation horizon")
 left=None if a.seconds is None else max(0,a.seconds-setup);C=Counter()
 with open(a.prompts,"r",encoding="utf-8")as src,open(a.out,"w",encoding="utf-8")as dest:
  for z in prediction_lines(M,(json.loads(line)for line in src if line.strip()),a.mode,h,left):
   dest.write(json.dumps(z,separators=(",",":"))+"\n");C[z["status"]]+=1
 return dict(scope="frozen FP32 MemN2N, prompt-only first-LF free greedy; no gold/task fields; previous QA ignored",
  mode=a.mode,queries=sum(C.values()),status=dict(C),horizon=h,cp_bytes=len(cp),cp_decode_setup_incl_import_s=setup,
  whole_elapsed_s=perf_counter()-START,threads=a.threads,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

def main():
 p=argparse.ArgumentParser();S=p.add_subparsers(dest="cmd",required=True);a=S.add_parser("fit")
 a.add_argument("--raw",required=True);a.add_argument("--metadata",required=True);a.add_argument("--out",required=True)
 a.add_argument("--seconds",type=float,required=True);a.add_argument("--calibration-seconds",type=float,required=True)
 a.add_argument("--threads",type=int,required=True);a.add_argument("--epochs",type=int,default=60)
 a.add_argument("--embedding",type=int,default=50);a.add_argument("--hops",type=int,default=3)
 a.add_argument("--batch",type=int,default=32);a.add_argument("--seed",type=int,default=0);a.add_argument("--no-linear-start",action="store_true")
 a.add_argument("--validation-stories",type=int);a.add_argument("--cp-cap",type=int)
 a.add_argument("--byte-cap",type=int);a.add_argument("--story-cap",type=int)
 a=S.add_parser("predict");a.add_argument("--cp",required=True);a.add_argument("--prompts",required=True);a.add_argument("--out",required=True)
 a.add_argument("--mode",choices=("fresh","free_sequential"),default="fresh");a.add_argument("--horizon",type=int)
 a.add_argument("--seconds",type=float);a.add_argument("--threads",type=int,required=True)
 a=p.parse_args();print(json.dumps(fit_cli(a)if a.cmd=="fit"else predict_cli(a)),flush=True)
if __name__=="__main__":main()
