"""RAWLM1: frozen common raw-byte LM assay, no fitting or corpus fetch.

Freeze names actual portable checkpoints, same source identity, C evidence,
and resource contracts BEFORE unseen data is admitted. Evaluate every target
in the full document, and the same late target set under full and warmed
suffix histories. Models reset only at declared view boundaries.
"""
import argparse,ast,hashlib,io,json,math,os,resource,subprocess,sys,time
import importlib.util,importlib.metadata
from pathlib import Path
from fractions import Fraction as F
from collections import defaultdict

START=time.monotonic()
TAG="RAWLM1"
class Refused(RuntimeError):pass
def sha(x):return hashlib.sha256(x).hexdigest()
def shafile(p):
 h=hashlib.sha256()
 with open(p,"rb")as f:
  for block in iter(lambda:f.read(io.DEFAULT_BUFFER_SIZE),b""):h.update(block)
 return h.hexdigest()
def field(x,key):
 for k in key.split("."):x=x[k]
 return x
def load(p):return json.loads(Path(p).read_text())
def atomic_json(p,x):
 p=Path(p);t=p.with_name(p.name+".tmp")
 t.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+"\n");os.replace(t,p)
def integer(x,minimum=0):
 if type(x)is not int or x<minimum:raise ValueError("declared nonnegative integer")
 return x
def number(x,minimum=0):
 if type(x)not in (int,float)or not math.isfinite(x)or x<=minimum:raise ValueError("declared positive finite resource")
 return x
def digest(x):
 if type(x)is not str or len(x)!=64 or any(c not in "0123456789abcdef"for c in x):raise ValueError("SHA256")
 return x
def source_sha(m):
 v=m.get("sha256",m.get("sha"))
 if "sha256"in m and "sha"in m and m["sha256"]!=m["sha"]:raise ValueError("conflicting source digest")
 return digest(v)
def remaining(end):
 s=end-time.monotonic()
 if s<=0:raise Refused("declared elapsed budget")
 return s
def as_cap(v):
 v=integer(v,1);soft,hard=resource.getrlimit(resource.RLIMIT_AS)
 if soft!=resource.RLIM_INFINITY:v=min(v,soft)
 if hard!=resource.RLIM_INFINITY:v=min(v,hard)
 resource.setrlimit(resource.RLIMIT_AS,(v,hard));return v
def rss():return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

def framing(m,N):
 O=tuple(m["offsets"])
 if len(O)<2 or any(type(x)is not int for x in O)or O[0]!=0 or O[-1]!=N or any(a>b for a,b in zip(O,O[1:])):raise ValueError("actual complete-document offsets")
 if "bytes"in m and m["bytes"]!=N or "docs"in m and m["docs"]!=len(O)-1:raise ValueError("declared raw extent")
 return O

def local_closure(entries,root,extra=()):
 # Conservative recursive static local Python import closure of the
 # actual decoder/runner. Explicit dynamically loaded files must be
 # named separately in the freeze; no glob of corpus/checkpoint files.
 root=Path(root).resolve();Q=[Path(p).resolve()for p in entries];done=set();files=set(Path(p).resolve()for p in extra)
 Q.extend(p for p in files if p.suffix==".py")
 while Q:
  p=Q.pop()
  if p in done:continue
  done.add(p);files.add(p)
  for node in ast.walk(ast.parse(p.read_text())):
   mods=[v.name for v in node.names]if isinstance(node,ast.Import)else [node.module]if isinstance(node,ast.ImportFrom)and node.module else []
   for mod in mods:
    # Actual stage is a flat local source tree; also admit its packages.
    q=root.joinpath(*mod.split("."))
    for f in (q.with_suffix(".py"),q/"__init__.py",root/(mod.split(".")[0]+".py"),root/mod.split(".")[0]/"__init__.py"):
     if f.is_file()and f.resolve()not in done:Q.append(f.resolve())
 return sorted(map(str,files))

def native_closure(paths):
 # ldd on the actual trusted local compiled evaluator libraries, and
 # optional installed numerical extension; transitive resolved file paths.
 # System vDSO is not a disk file. Unknown dependency means refusal.
 F=set()
 for p in sorted(set(map(str,paths))):
  F.add(str(Path(p).resolve()))
  q=subprocess.run(["ldd",p],text=True,capture_output=True,check=True)
  for line in q.stdout.splitlines():
   if "not found"in line:raise ValueError(("unresolved native dependency",p))
   a=line.split("=>",1)[-1].strip().split()
   if a and a[0].startswith("/"):
    f=Path(a[0]).resolve()
    if not f.is_file():raise ValueError("native dependency file absent")
    F.add(str(f))
 return sorted(F)

def runtime_identity(gradient):
 # Same actual local Python and load-path contract. Native binaries and
 # resolved linked files separately hashed. Package versions/origins,
 # distribution manifest and actual native numerical core bind the
 # optional FP backend; this is not a universal hardware bit identity.
 R={"python":str(Path(sys.executable).resolve()),"version":sys.version,"platform":sys.platform,
 "environment":{k:os.environ.get(k)for k in ("PYTHONPATH","LD_LIBRARY_PATH","LD_PRELOAD","OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS")}}
 E=[];N=[]
 if gradient:
  R["packages"]={}
  for name in ("torch","numpy"):
   spec=importlib.util.find_spec(name)
   if spec is None or not spec.origin:raise ValueError("actual numerical runtime unavailable")
   p=Path(spec.origin).resolve();d=importlib.metadata.distribution(name);r=d.read_text("RECORD")
   R["packages"][name]={"version":d.version,"origin":str(p),"record_digest":None if r is None else sha(r.encode())}
   E.append(str(p))
   if name=="torch":x=tuple(p.parent.glob("_C*.so"))
   else:x=tuple(p.parent.glob("**/_multiarray_umath*.so"))
   if not x:raise ValueError(("actual numerical core not found",name))
   N.extend(str(v.resolve())for v in x)
 return R,E,N

def freeze(spec_path,out):
 """No source/unseen raw read. Caller must set this before retrieval.
 Actual training reports and context evidence are hashed, not invented.
 """
 S=load(spec_path)
 if not {"source","context","resources","arms"}.issubset(S)or set(S)-{"source","context","resources","arms","decoder_files"}:raise ValueError("freeze specification fields")
 src=S["source"];meta_path=str(Path(src["metadata"]).resolve());meta=load(meta_path)
 src_hash=source_sha(meta);N=integer(meta["offsets"][-1],1);O=framing(meta,N)
 hs=meta.get("document_sha256",meta.get("document_hashes"))
 if hs is not None:
  if len(hs)!=len(O)-1:raise ValueError("source document digest extent")
  hs=[digest(x)for x in hs]
 C=integer(S["context"]["bytes"],1);basis=S["context"]["basis"]
 if type(basis)is not str or not basis.strip():raise ValueError("justify C from prior source/context contract")
 ev=S["context"].get("evidence")
 ev=None if ev is None else {"path":str(Path(ev).resolve()),"sha256":shafile(ev)}
 res=S["resources"];lim=integer(res["as_limit"],1);sec=number(res["seconds_per_arm"])
 hard=res.get("hard_seconds_per_arm")
 if hard is not None and number(hard)<sec:raise ValueError("hard deadline below soft budget")
 actual_freeze_cap=as_cap(lim)
 arms=[];roles={};names=set()
 allowed={"pst","fng","dgr","btm1","brm1"}
 for a in S["arms"]:
  n=a["name"];r=a["role"];k=a["kind"]
  if not isinstance(n,str)or not n or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"for c in n)or n in names or r in roles or k not in allowed:raise ValueError("unique arm name/role and actual decoder")
  names.add(n);roles[r]=n
  f=str(Path(a["checkpoint"]).resolve());cp=Path(f).read_bytes()
  if not cp:raise ValueError("actual portable code")
  train=str(Path(a["training_report"]).resolve());tr=load(train)
  # Explicit reported source identity; caller may supply report field alias
  # only if actual training report contains that value.
  key=a.get("source_sha_field","source.sha256"if k in ("pst","brm1")else"source_sha")
  if digest(field(tr,key))!=src_hash:raise ValueError(("unmatched training source",n,key))
  # Bind exact actual output CP to recorded training result, when the report
  # declares such a field; derived ablations are checked from full CP below.
  ck=a.get("checkpoint_sha_field")
  if ck is not None and digest(field(tr,ck))!=sha(cp):raise ValueError(("training checkpoint mismatch",n))
  if r not in ("operation_off","identity") and ck is None:raise ValueError("bind trained output checkpoint in actual report")
  rt=dict(a.get("runtime",{}))
  if k in ("pst","fng","dgr"):
   default="libdgr_online.so"if k=="dgr"else"libfrozen_context_native.so"
   lib=Path(rt.get("library",default)).resolve()
   rt["library"]=str(lib)
   rt["library_sha256"]=shafile(lib)if lib.is_file()else None
   if k=="dgr"and rt["library_sha256"]is None:raise ValueError("actual DGR native library missing")
   rt["cache_bytes"]=integer(rt.get("cache_bytes",0))
   rt["memo_entries"]=integer(rt.get("memo_entries",0))
  elif k=="btm1":
   if cp[:4]!=b"BTM1":raise ValueError("actual BTM1")
   rt["threads"]=integer(rt["threads"],1);rt["batch"]=integer(rt["batch"],1)
  else:
   from byte_recurrent_lm import header
   d,K,theta,lam=header(cp)
   if integer(tr["actual_full_source_epochs"],1)<1 or tr["roundtrip"]!="verified actual selected CP":raise ValueError("actual full-source recurrent checkpoint not admitted")
   rt["threads"]=integer(rt["threads"],1);rt["block"]=integer(rt["block"],1);rt["workspace_bytes"]=integer(rt["workspace_bytes"])
   rt["actual_cache_capacity"]=K;rt["actual_cache_theta"]=theta;rt["actual_cache_lambda"]=lam;rt["actual_recurrent_width"]=d
  arms.append({"name":n,"role":r,"kind":k,"checkpoint":f,"sha256":sha(cp),"bytes":len(cp),"training_report":train,"training_report_sha256":shafile(train),"source_sha_field":key,"checkpoint_sha_field":ck,"runtime":rt})
 required={"joint","operation_off","identity","identity_memory"}
 if not required.issubset(roles):raise ValueError("joint, exact operation-off, compact identity, strong identity-memory required")
 A={a["role"]:a for a in arms}
 if A["joint"]["kind"]!="pst"or A["operation_off"]["kind"]!="pst"or A["identity"]["kind"]!="pst"or A["identity_memory"]["kind"]!="dgr":raise ValueError("actual PST and DGR interfaces")
 from predictive_state_operations import Model
 full=Model.read(Path(A["joint"]["checkpoint"]).read_bytes())
 for role,compact in (("operation_off",False),("identity",True)):
  if Path(A[role]["checkpoint"]).read_bytes()!=full.identity_arm(compact=compact).wire():raise ValueError(("not exact frozen intervention",role))
 from phase102_causal_provider import provider_read
 from phase109_direct_provider import direct_read
 w=Path(A["identity_memory"]["checkpoint"]).read_bytes()
 writer=direct_read(w)[0]if w[:4]==b"DGR1"else w
 same=provider_read(writer)[0]==full.base
 gradient=any(a["kind"]in ("btm1","brm1")for a in arms)
 if any((a["role"]=="gradient")!=(a["kind"]in ("btm1","brm1"))for a in arms):raise ValueError("gradient comparison requires actual supported baseline")
 gkind=A["gradient"]["kind"]if gradient else None
 root=Path(__file__).resolve().parent
 runtime,external,numerical=runtime_identity(gradient)
 files=local_closure([__file__],root,S.get("decoder_files",[]))
 roots=sorted(set([a["runtime"]["library"]for a in arms if a["runtime"].get("library_sha256")is not None]+numerical))
 native=native_closure(roots)
 M={"schema":TAG,"source":{"sha256":src_hash,"bytes":N,"docs":len(O)-1,"metadata":meta_path,"metadata_sha256":shafile(meta_path),"document_sha256":hs},
 "context":{"bytes":C,"basis":basis,"evidence":ev},"resources":{"as_limit":lim,"seconds_per_arm":sec,"hard_seconds_per_arm":hard},
 "arms":arms,"relations":{"identity_off_exact_reset0":True,"identity_memory_same_frozen_literal":same},"frozen_before_unseen_contract":True,
 "runner_sha256":shafile(__file__),"decoder_files":[{"path":p,"sha256":shafile(p)}for p in sorted(set(files+external))],
 "runtime":runtime,"runtime_python_sha256":shafile(runtime["python"]),"native_files":[{"path":p,"sha256":shafile(p)}for p in native],
 "native_roots":roots,
 "comparison_scope":{"gradient_frozen":gradient,"gradient_kind":gkind,"gradient_role":"actual BRM1 source-trained persistent recurrent state; source-selected cache if active"if gkind=="brm1"else"actual BTM1 finite-context comparison, not neural-cache recurrent frontier"if gradient else"not admitted; no matched gradient mechanism conclusion"}}
 if Path(out).exists():raise ValueError("do not overwrite prior freeze manifest")
 M["frozen_unix"]=time.time();M["freeze_cost"]={"seconds_before_report":time.monotonic()-START,"peak_rss_kib":rss(),"actual_AS_limit":actual_freeze_cap}
 atomic_json(out,M);return M

def geometry(O,C):
 # Full = every position. Full-late set starts at offset 2C per doc.
 # Suffix view starts at s-C; first C bytes are unscored warmup.
 N=O[-1];late=sum(max(0,b-a-2*C)for a,b in zip(O,O[1:]))
 windows=sum((max(0,b-a-2*C)+C-1)//C for a,b in zip(O,O[1:]))
 replay=N+late+C*windows
 if replay>3*N:raise AssertionError("warm+target geometry")
 return {"full_targets":N,"late_targets":late,"suffix_windows":windows,"warm_bytes":C*windows,"requested_view_bytes":replay,"docs":len(O)-1,"C":C}

def views(O,C):
 for a,b in zip(O,O[1:]):
  yield a,a,b,min(b,a+2*C),"full"
 for a,b in zip(O,O[1:]):
  for s in range(a+2*C,b,C):yield s-C,s,min(b,s+C),s,"suffix"

# Bounded dyadic product arithmetic: exact outward operations on actual
# interval endpoints; no huge prefix numerator/denominator materialization.
ONE=(1,0);ZERO=(0,0);MAXM=(1<<64)-1
def endpoint(n,d,upper):
 if n<0 or d<=0:raise ValueError("positive rational")
 if n>d:
  if not upper:raise ValueError("lower probability >1")
  n=d
 if not n:return ZERO
 k=n.bit_length()-d.bit_length()
 if (n<d<<k if k>=0 else n<<(-k)<d):k-=1
 s=63-k;m,r=divmod(n<<s,d);m+=int(upper and r!=0)
 if m>MAXM:m=(m+1)//2;s-=1
 return m,-s

def affine_endpoint(p,b,u,z,upper):
 m,e=p
 if not 0<=m<=MAXM or type(e)is not int:raise ValueError("native directed endpoint")
 if not m:return endpoint(u,z,upper)
 if e>=0:return endpoint((b*m<<e)+u,z,upper)
 return endpoint(b*m+(u<<(-e)),z<<(-e),upper)

def compare(a,b):
 m,e=a;n,f=b
 if not m or not n:return (m>n)-(m<n)
 x=m.bit_length()+e;y=n.bit_length()+f
 if x!=y:return (x>y)-(x<y)
 # if top exponent equals, alignment difference is bounded mantissa width
 if e>=f:m<<=e-f
 else:n<<=f-e
 return (m>n)-(m<n)

def multiply(a,b,upper):
 m,e=a;n,f=b
 if not m or not n:return ZERO
 p=m*n;s=max(0,p.bit_length()-64);z=p>>s
 if upper and p!=(z<<s):z+=1
 if z>MAXM:z=(z+1)//2;s+=1
 return z,e+f+s

class Product:
 def __init__(self):self.lo=self.hi=ONE;self.n=0
 def add(self,p):
  a,b=p
  if any(type(m)is not int or not 0<=m<=MAXM or type(e)is not int for m,e in (a,b))or compare(a,b)>0 or compare(a,ONE)>0 or compare(b,ZERO)<=0:raise ValueError("proper directed target probability")
  if compare(b,ONE)>0:b=ONE
  self.lo=multiply(self.lo,a,False);self.hi=multiply(self.hi,b,True);self.n+=1
 def nll(self,bits):
  from morphology_raw_prequential import log_ticks
  def log(a):
   m,e=a
   if not m:return None
   n=m.bit_length()-1;lo,hi=(0,0)if m==1<<n else log_ticks(F(m,1<<n),bits);k=(e+n)<<bits
   return k+lo,k+hi
  H=log(self.hi);L=log(self.lo)
  return {"targets":self.n,"product":[self.lo,self.hi],"nll_ticks":[max(0,-H[1]),None if L is None else max(0,-L[0])],"tick_bits":bits,"law_status":"directed"}

class ExactPST:
 """Actual proper PST/FNG. Native public AC and target R32 when feasible;
 exact same-law bounded-history reference if initial native admission fails.
 Runtime refusal never resets mid-view or substitutes another model.
 """
 def __init__(self,kind,cp,rt,cap,end):
  from predictive_state_operations import Model
  from frozen_context_native import NativeFrozen,ExactFrozen,Unresolved
  self.M=Model.read(cp)if kind=="pst"else Model(cp)
  self.r=tuple((row.base,dict(row.extra),row.total)for row in self.M.rows);self.end=end;self.s=0;self.h=b"";self.B=None;self.S=None;self.F=None;self.init_refusal=None
  self.neutral=self.M.neutral()
  try:
   if rt["library_sha256"]is None:raise Unresolved("native library not admitted in freeze")
   self.B=NativeFrozen(rt["library"],self.M.base,cap,remaining(end),memo_entries=rt["memo_entries"]);self.S=self.B.session()
   self.route="native_frozen_directed_pst_replay"
  except (Unresolved,MemoryError,OSError)as e:
   if self.S is not None:self.S.close();self.S=None
   if self.B is not None:self.B.close();self.B=None
   self.init_refusal=str(e);remaining(end)
   self.F=ExactFrozen(self.M.base);self.route="exact_rational_reference_pst_replay"
 def reset(self):
  self.s=0;self.h=b""
  if self.S is not None:self.S.reset()
 def step(self,c,scored):
  remaining(self.end)
  if self.S is not None:
   leaf=self.S.leaf()if not self.neutral else 0;p=self.S.observe(c)
  else:
   leaf=self.F.leaf(self.h);p=self.F.probability(leaf,c,deadline=self.end)if scored else None
  b,U,z=self.r[self.s]
  if scored:
   u=U.get(c,0)
   if self.S is None:
    q=(b*p+u)/z;q=(endpoint(q.numerator,q.denominator,False),endpoint(q.numerator,q.denominator,True))
   else:q=p if b==z else tuple(affine_endpoint(v,b,u,z,up)for v,up in zip(p,(False,True)))
  else:q=None
  if not self.neutral:self.s=self.M.action(self.M.key(leaf,c))[self.s]
  if self.F is not None:
   D=self.F.D;self.h=(self.h+bytes((c,)))[-D:]if D else b""
  return q
 def stats(self):
  s={"route":self.route,"native_init_refusal":self.init_refusal,"private_states":self.M.K,"operation_maps":len(self.M.ops),"guards":len(self.M.dispatch)}
  if self.S is not None:s.update(native_preparation=self.B.preparation,native_session=self.S.stats(),native_plan=self.B.plan())
  else:s.update(public_context_depth=self.F.D,public_contexts=len(self.F.contexts))
  return s
 def close(self):
  if self.S is not None:self.S.close();self.S=None
  if self.B is not None:self.B.close();self.B=None

class DGR:
 def __init__(self,cp,rt,cap,end,horizon):
  from dgr_online import NativeDGRReplay
  self.end=end;self.M=NativeDGRReplay(rt["library"],cp,cap,remaining(end),horizon=horizon,cache_bytes=rt["cache_bytes"],route="interval")
 def reset(self):self.M.reset()
 def step(self,c,scored):
  p=self.M.observe(c,remaining(self.end));return p if scored else None
 def stats(self):return {"route":"native_directed_DGR","preparation":self.M.preparation,"last_view":self.M.stats(),"provider":self.M.provider_stats()}
 def close(self):self.M.close()

class BTM:
 """Optional actual source-trained BTM1. Full effective history is its
 declared causal context T. Recompute strict sliding window (no hidden KV
 cache, no chunk-reset scoring). Actual input-token work is reported. FP
 logsumexp of decoded checkpoint logits, never an exact certificate.
 """
 def __init__(self,cp,rt,end):
  import numpy as np,torch
  from phase96_tiny_transformer import decode
  torch.set_num_threads(rt["threads"]);torch.set_num_interop_threads(1)
  self.np=np;self.torch=torch;self.M=decode(cp).eval();self.T=self.M.T;self.batch=rt["batch"];self.end=end
  self.calls=self.tokens=0
  if self.T<1:raise ValueError("actual BTM context")
 def view(self,raw,a,s,b):
  T=self.T;np=self.np;torch=self.torch;X=np.frombuffer(raw,dtype=np.uint8)
  with torch.inference_mode():
   # At position t<a+T, input BOS+raw[a:t]; a single causal
   # prefill computes those prediction positions without future visibility.
   e=min(b,a+T)
   if s<e:
    remaining(self.end);x=np.empty((1,e-a),np.int64);x[0,0]=256;x[0,1:]=X[a:e-1];Z=self.M(torch.from_numpy(x))[0,s-a:e-a].to(torch.float64)
    Y=torch.from_numpy(X[s:e].astype(np.int64));v=(torch.logsumexp(Z,dim=-1)-Z[torch.arange(e-s),Y])/math.log(2)
    self.calls+=1;self.tokens+=e-a;yield s,v.tolist()
   # For t>=a+T use only preceding T observed bytes. Every
   # independent window is legal at its actual reset-origin history.
   s=max(s,a+T)
   while s<b:
    remaining(self.end);e=min(b,s+self.batch);x=np.empty((e-s,T),np.int64)
    for row,i in enumerate(range(s,e)):x[row]=X[i-T:i]
    Z=self.M(torch.from_numpy(x))[:,-1,:].to(torch.float64);Y=torch.from_numpy(X[s:e].astype(np.int64));v=(torch.logsumexp(Z,dim=-1)-Z[torch.arange(e-s),Y])/math.log(2)
    self.calls+=1;self.tokens+=(e-s)*T;yield s,v.tolist();s=e
 def stats(self):return {"route":"BTM1_strict_window_recompute_FP32_logits_FP64_logsumexp","effective_context":self.T,"batch":self.batch,"model_calls":self.calls,"model_input_tokens":self.tokens,"threads":self.torch.get_num_threads()}
 def close(self):self.M=None

def summary(Q,bits):
 r=Q.nll(bits);l,h=r["nll_ticks"];r["nll_bits_display"]=[l/(1<<bits),None if h is None else h/(1<<bits)];return r

def score_exact(M,raw,O,C,end,bits,receipt):
 A={k:Product()for k in ("full","late_full","late_suffix")}
 processed=warm=0
 try:
  for a,s,b,L,mode in views(O,C):
   remaining(end);M.reset()
   for i in range(a,b):
    p=M.step(raw[i],i>=s);processed+=1;warm+=int(i<s)
    if i<s:continue
    if mode=="suffix":A["late_suffix"].add(p)
    else:
     A["full"].add(p)
     if i>=L:A["late_full"].add(p)
 finally:
  receipt.update(scores={k:summary(v,bits)for k,v in A.items()},view_bytes_completed=processed,warm_view_bytes_completed=warm)
 return receipt

def score_fp(M,raw,O,C,end,receipt):
 # Compensated summation of actual per-batch NLL; no certified interval.
 A={k:[0.,0.,0]for k in ("full","late_full","late_suffix")}
 def add(k,v):
  if any(not math.isfinite(t)or t<0 for t in v):raise Refused("invalid/nonfinite FP loss")
  x=math.fsum(v);r=A[k];s=x-r[1];q=r[0]+s;r[1]=(q-r[0])-s;r[0]=q;r[2]+=len(v)
 processed=warm=0
 try:
  for a,s,b,L,mode in views(O,C):
   remaining(end);next_pos=s
   for p,v in M.view(raw,a,s,b):
    if p!=next_pos or p+len(v)>b:raise ValueError("FP target extent")
    next_pos+=len(v)
    if mode=="suffix":add("late_suffix",v)
    else:
     add("full",v);add("late_full",v[max(0,L-p):])
   if next_pos!=b:raise ValueError("FP missing target")
   processed+=b-a;warm+=s-a
 finally:
  receipt.update(scores={k:{"targets":n,"nll_bits_display":z,"law_status":"FP_not_certified"}for k,(z,_,n)in A.items()},view_bytes_completed=processed,warm_view_bytes_completed=warm)
 return receipt

def worker(manifest,raw_path,meta_path,phase,name,out):
 t0=START;M0=load(manifest);a=next(a for a in M0["arms"]if a["name"]==name)
 R={"schema":TAG,"arm":a,"phase":phase,"status":"incomplete","complete":False};observer=None
 try:
  cap=as_cap(M0["resources"]["as_limit"]);end=t0+M0["resources"]["seconds_per_arm"];remaining(end);R["actual_AS_limit"]=cap
  raw=Path(raw_path).read_bytes();m=load(meta_path);h=sha(raw);O=framing(m,len(raw));G=geometry(O,M0["context"]["bytes"])
  if not raw:raise ValueError("nonempty evaluation tape")
  if h!=source_sha(m):raise ValueError("actual raw SHA")
  if phase=="source":
   if h!=M0["source"]["sha256"]or tuple(O)!=framing(load(M0["source"]["metadata"]),len(raw))or shafile(M0["source"]["metadata"])!=M0["source"]["metadata_sha256"]:raise ValueError("frozen source identity/framing")
   disjoint="source_fit_exposed"
  elif phase=="unseen":
   if h==M0["source"]["sha256"]or digest(m.get("freeze_sha256",m.get("freeze_sha")))!=shafile(manifest):raise ValueError("unseen manifest binding")
   hs=M0["source"]["document_sha256"]
   if hs is None:disjoint="declared prospective document split (source document hash ledger absent)"
   else:
    H=set(hs)
    if any(sha(memoryview(raw)[u:v])in H for u,v in zip(O,O[1:])):raise ValueError("byte-identical source document in unseen split")
    disjoint="no byte-identical source documents; population/group provenance still external"
  else:raise ValueError("evaluation split")
  cp=Path(a["checkpoint"]).read_bytes()
  if len(cp)!=a["bytes"]or sha(cp)!=a["sha256"]or shafile(a["training_report"])!=a["training_report_sha256"]:raise ValueError("frozen arm changed")
  rt=a["runtime"]
  if "library"in rt and rt["library_sha256"] is not None and shafile(rt["library"])!=rt["library_sha256"]:raise ValueError("frozen backend changed")
  if shafile(__file__)!=M0["runner_sha256"]or any(shafile(p["path"])!=p["sha256"]for p in M0["decoder_files"]):raise ValueError("frozen runner/decoder source changed")
  R.update(raw_sha256=h,freeze_sha256=shafile(manifest),geometry=G,document_disjointness=disjoint,code_bytes=len(cp),input_seconds=time.monotonic()-t0)
  named=cap-len(raw)-len(cp)
  if named<=0:raise Refused("raw and portable code exceed named address-space budget")
  start=time.monotonic();k=a["kind"];C=G["C"]
  if k in ("pst","fng"):observer=ExactPST(k,cp,rt,named,end)
  elif k=="dgr":observer=DGR(cp,rt,named,end,max((v-u for u,v in zip(O,O[1:])),default=0))
  elif k=="btm1":observer=BTM(cp,rt,end)
  elif k=="brm1":
   import torch
   from byte_recurrent_lm import Reader,header,LAYERS
   torch.set_num_threads(rt["threads"]);torch.set_num_interop_threads(1)
   d,K,_,_=header(cp);resident=(4*d+8)*min(K,max(v-u for u,v in zip(O,O[1:])))+LAYERS*2*d*4
   if resident>named:raise Refused("frozen recurrent state named cap")
   observer=Reader(cp,rt["block"],min(rt["workspace_bytes"],named-resident),end)
  else:raise ValueError("unsupported frozen arm")
  R["prepare_seconds"]=time.monotonic()-start;start=time.monotonic()
  bits=max(1,(8*len(raw)).bit_length())
  try:
   if k in ("btm1","brm1"):score_fp(observer,raw,O,C,end,R)
   else:score_exact(observer,raw,O,C,end,bits,R)
  finally:R["evaluation_seconds"]=time.monotonic()-start
  A=R["scores"];n=G["full_targets"];l=G["late_targets"]
  if [A[x]["targets"]for x in ("full","late_full","late_suffix")]!=[n,l,l]:raise AssertionError("paired actual target geometry")
  if R["view_bytes_completed"]!=G["requested_view_bytes"]or R["warm_view_bytes_completed"]!=G["warm_bytes"]:raise AssertionError("requested view extent")
  for z in A.values():
   p=z["nll_bits_display"];n=z["targets"];z["bpb"]=None if not n else [None if x is None else x/n for x in p]if isinstance(p,list)else p/n
  S=A["full"]
  if S["law_status"]=="directed":
   lo,hi=S["nll_ticks"];fee=8*len(cp)*(1<<bits);S["paid_ticks"]=[lo+fee,None if hi is None else hi+fee]
   S["paid_bits_display"]=[q/(1<<bits)if q is not None else None for q in S["paid_ticks"]]
   R["status"]="directed_complete" if all(s["nll_ticks"][1]is not None for s in A.values())else"directed_complete_unbounded_upper"
  else:S["paid_bits_display"]=S["nll_bits_display"]+8*len(cp);R["status"]="FP_complete"
  S["paid_bpb"]=[None if x is None else x/G["full_targets"]for x in S["paid_bits_display"]]if isinstance(S["paid_bits_display"],list)else S["paid_bits_display"]/G["full_targets"]
  R["complete"]=True
 except (Refused,MemoryError,TimeoutError)as e:R.update(status="resource_refusal",error=type(e).__name__+": "+str(e))
 except Exception as e:
  # Native Unresolved is explicit refusal; malformed CP/logic error is not.
  R.update(status="resource_refusal"if type(e).__name__ in ("Unresolved","Refused")else"error",error=type(e).__name__+": "+str(e))
 finally:
  if observer is not None:
   try:R["backend"]=observer.stats()
   except Exception as e:R["backend_stats_error"]=type(e).__name__
   try:observer.close()
   except Exception as e:R["close_error"]=type(e).__name__
  R.update(total_seconds=time.monotonic()-t0,peak_rss_kib=rss(),deadline_overrun_seconds=max(0,time.monotonic()-t0-M0["resources"]["seconds_per_arm"]))
  atomic_json(out,R)
 return R

def diff(a,b):
 # Score difference a-b in bits. Exact only if BOTH directed ticks
 # share precision and finite endpoints. No FP tolerance masquerades as proof.
 if a["targets"]!=b["targets"]:raise ValueError("target extent mismatch")
 if a["law_status"]==b["law_status"]=="directed":
  if a["tick_bits"]!=b["tick_bits"]:raise ValueError("tick precision mismatch")
  p,q=a["nll_ticks"];r,s=b["nll_ticks"]
  if None in (p,q,r,s):return {"status":"unresolved_unbounded"}
  k=a["tick_bits"];return {"status":"directed","ticks":[p-s,q-r],"tick_bits":k,"bits_display":[(p-s)/(1<<k),(q-r)/(1<<k)]}
 def fp(v):
  z=v["nll_bits_display"]
  return sum(z)/2 if isinstance(z,list)and None not in z else z if not isinstance(z,list)else None
 p,q=fp(a),fp(b);return {"status":"FP_or_mixed_not_certified","bits_display":None if p is None or q is None else p-q}
def subtract_gain(a,b):
 if a["status"]==b["status"]=="directed":
  if a["tick_bits"]!=b["tick_bits"]:raise ValueError("precision")
  p,q=a["ticks"];r,s=b["ticks"];k=a["tick_bits"];return {"status":"directed","ticks":[p-s,q-r],"tick_bits":k,"bits_display":[(p-s)/(1<<k),(q-r)/(1<<k)]}
 def midpoint(q):
  x=q.get("bits_display");return sum(x)/2 if isinstance(x,list)else x
 p,q=midpoint(a),midpoint(b);return {"status":"not_certified","bits_display":None if p is None or q is None else p-q}

def evaluate(manifest,raw,meta,phase,out,selected=None):
 t=time.monotonic();M=load(manifest)
 if M.get("schema")!=TAG or shafile(__file__)!=M["runner_sha256"]:raise ValueError("actual frozen manifest/runner")
 if selected is not None and selected not in {a["name"]for a in M["arms"]}:raise ValueError("unknown frozen arm")
 if Path(out).exists()or any(Path(str(out)+"."+a["name"]+".json").exists()for a in M["arms"]if selected is None or a["name"]==selected):raise ValueError("choose a new report prefix; never overwrite earlier assay")
 R={"schema":TAG,"freeze_sha256":shafile(manifest),"phase":phase,"comparison_scope":M["comparison_scope"],"arms":{},"comparisons":{},"coordinator_AS_limit":as_cap(M["resources"]["as_limit"])}
 # Whole shared runtime verification once before isolated workers. The
 # local immutable environment contract spans the complete assay. Actual
 # verification wall included in outer total; no repeated heavy hashing.
 r,_,_=runtime_identity(M["comparison_scope"]["gradient_frozen"])
 if r!=M["runtime"]or shafile(r["python"])!=M["runtime_python_sha256"]or native_closure(M["native_roots"])!=[p["path"]for p in M["native_files"]]:raise ValueError("frozen runtime changed")
 if any(shafile(p["path"])!=p["sha256"]for p in M["native_files"]+M["decoder_files"]):raise ValueError("frozen complete local/runtime dependency changed")
 R["shared_verification_seconds"]=time.monotonic()-t
 for a in M["arms"]:
  n=a["name"]
  if selected is not None and n!=selected:continue
  dst=str(out)+"."+n+".json";start=time.monotonic()
  cmd=[sys.executable,__file__,"_worker","--freeze",str(manifest),"--raw",str(raw),"--metadata",str(meta),"--phase",phase,"--out",dst,"--arm",n]
  try:
   p=subprocess.run(cmd,timeout=M["resources"]["hard_seconds_per_arm"],check=False)
   status="worker_exit_"+str(p.returncode)
  except subprocess.TimeoutExpired:status="hard_deadline"
  v=load(dst)if Path(dst).is_file()else{"status":status,"complete":False}
  v["outer_seconds"]=time.monotonic()-start;v["worker_exit"]=status;R["arms"][n]=v;atomic_json(out,R)
 D={a["role"]:R["arms"][a["name"]]for a in M["arms"]if a["name"]in R["arms"]and R["arms"][a["name"]].get("complete")}
 if "joint"in D:
  j=D["joint"];J=j["scores"]
  for role,b in D.items():
   if role=="joint":continue
   if j["geometry"]!=b["geometry"]or j["raw_sha256"]!=b["raw_sha256"]:raise ValueError("identical evaluation positions")
   B=b["scores"];g=diff(B["full"],J["full"]);late=diff(B["late_full"],J["late_full"]);suffix=diff(B["late_suffix"],J["late_suffix"])
   row={"full_raw_gain":g,"late_full_gain":late,"late_suffix_gain":suffix,"Gamma":subtract_gain(late,suffix)if J["late_full"]["targets"]else{"status":"no_late_targets"}}
   fee=8*(b["code_bytes"]-j["code_bytes"])
   if g["status"]=="directed":
    lo,hi=g["ticks"];k=g["tick_bits"];row["full_paid_gain"]={"status":"directed","ticks":[lo+(fee<<k),hi+(fee<<k)],"tick_bits":k,"bits_display":[lo/(1<<k)+fee,hi/(1<<k)+fee]}
   elif g.get("bits_display")is not None:row["full_paid_gain"]={"status":"FP_or_mixed_not_certified","bits_display":g["bits_display"]+fee}
   R["comparisons"][role]=row
 if "operation_off"in D and "identity"in D:
  a,b=D["operation_off"]["scores"]["full"],D["identity"]["scores"]["full"];g=diff(a,b)
  if g["status"]=="directed"and not g["ticks"][0]<=0<=g["ticks"][1]:raise AssertionError("exact intervention alias disagrees")
  R["operation_off_identity_alias_check"]=g
 R["total_outer_seconds"]=time.monotonic()-t;R["coordinator_peak_rss_kib"]=rss();R["all_requested_complete"]=bool(R["arms"])and all(v.get("complete")for v in R["arms"].values())
 R["gradient_complete"]=bool(D.get("gradient"));R["all_three_arm_raw_comparison_available"]=all(k in D for k in ("joint","identity_memory","gradient"))
 R["gradient_recurrent_comparator_complete"]=bool(D.get("gradient"))and D["gradient"]["arm"]["kind"]=="brm1"
 R["gradient_long_memory_matched"]=False # actual source-matched memory-capable arm is not equality of capacity/fidelity
 atomic_json(out,R);return R

def main():
 p=argparse.ArgumentParser(description=__doc__);S=p.add_subparsers(dest="command",required=True)
 q=S.add_parser("freeze");q.add_argument("--spec",required=True);q.add_argument("--out",required=True)
 for cmd in ("evaluate","_worker"):
  q=S.add_parser(cmd)
  for n in ("freeze","raw","metadata","out"):q.add_argument("--"+n,required=True)
  q.add_argument("--phase",choices=("source","unseen"),required=True);q.add_argument("--arm",required=cmd=="_worker")
 a=p.parse_args()
 if a.command=="freeze":freeze(a.spec,a.out)
 elif a.command=="evaluate":evaluate(a.freeze,a.raw,a.metadata,a.phase,a.out,a.arm)
 else:worker(a.freeze,a.raw,a.metadata,a.phase,a.arm,a.out)
if __name__=="__main__":main()

