"""Learn stateful two-hole write / one-hole read templates on raw rows. No language execution.
Whole-doc learned raw tree optionally provides extra lexical anchor proposals; no AST/answer metadata.
"""
import base64,bisect,collections,hashlib,itertools,json,math,re,struct,time
from dataclasses import dataclass
from pretrain_raw_tree_prefix import Prefix
RAWROLE=[(40,41),(91,93),(123,125)] # frozen independently learned published RTS1, supplied as a replaceable argument
@dataclass
class Row:
 raw:bytes
 body:bytes
 indent:bytes
 ending:bytes
 doc:int
 i:int
 keys:tuple
def document_lines(d):
 # LF is the previously learned archive boundary; other control characters not split.
 a=d.split(b'\n')
 return [p+b'\n' for p in a[:-1]]+([a[-1]] if a[-1] else [])
def rows(ds,pairs=RAWROLE):
 R=[];start=[];docs=[]
 for did,d in enumerate(ds):
  tree=Prefix(pairs);off=0;begin=len(R);lst=[]
  for i,raw in enumerate(document_lines(d)):
   no=raw[:-1] if raw.endswith(b'\n') else raw;body=no.strip(b' \t');n=len(no)-len(no.lstrip(b' \t'));indent=no[:n];ending=raw[n+len(body):];sp={(0,len(body))} if body else set()
   # Generic proposal only: Unicode-independent byte lexical runs; deployment key can be any nonempty span.
   for g in re.finditer(rb'[A-Za-z_][A-Za-z_0-9]*',body):sp.add(g.span())
   for b in raw:
    z=tree.observe(b)
    if z is not None and z.kind=='closed' and z.well_nested and z.start>=off+n and z.end<=off+n+len(body):sp.add((z.start-off-n,z.end-off-n))
   lst.append(len(R));R.append(Row(raw,body,indent,ending,did,i,tuple(sorted(sp))));off+=len(raw)
  docs.append(lst);start.append(begin)
 return R,docs
def witnesses(R,docs):
 E=collections.Counter();values=collections.defaultdict(set);examples=0
 for seq in docs:
  before=[]
  for i,j in zip(seq,seq[1:]):
   q,y=R[i],R[j];body=y.body
   if body and q.body and y.raw.endswith(b'\n'):
    # Only propose examples beyond current-line literal copy. This is a heuristic candidate generator, not a safe exclusion from all possible models.
    if body not in q.body:
     for wi in before:
      w=R[wi].body
      if len(w)<=len(body) or not w.endswith(body):continue
      part=w[:-len(body)]
      for a,b in q.keys:
       key=q.body[a:b];p=part.find(key)
       while p>=0:
        pre=part[:p];sep=part[p+len(key):]
        if sep and part.find(sep,len(pre))==p+len(key):
         fmt=None if q.indent==y.indent else y.indent
         t=(pre,sep,q.body[:a],q.body[b:],fmt,y.ending)
         E[t]+=1;values[t].add(key);examples+=1
        p=part.find(key,p+1)
   before.append(i)
 return E,values,examples
def pack(t,tick,policy):
 if not tick:return b''
 a,b,c,d,f,e=t;body=b''.join(len(v).to_bytes(2,'big')+v for v in (a,b,c,d,f or b'',e))
 return b'NB1'+bytes([policy,tick,int(f is None)])+body
def unpack(w):
 if not w:return None,0,0
 if len(w)<6 or w[:3]!=b'NB1' or w[3]>2 or not w[4] or w[5]>1:raise ValueError('NB1')
 i=6;v=[]
 for _ in range(6):
  if i+2>len(w):raise ValueError('framing')
  n=int.from_bytes(w[i:i+2],'big');i+=2
  if i+n>len(w):raise ValueError('trunc')
  v.append(w[i:i+n]);i+=n
 if i!=len(w) or not v[1] or not v[-1].endswith(b'\n'):raise ValueError('shape')
 if w[5]:v[4]=None
 return tuple(v),w[4],w[3]
def writeval(t,s):
 a,b=t[:2]
 if not s.startswith(a):return None
 j=s.find(b,len(a))
 if j<=len(a) or j+len(b)>=len(s):return None
 return s[len(a):j],s[j+len(b):]
def readkey(t,s):
 c,d=t[2:4]
 if not s.startswith(c) or not s.endswith(d) or len(s)<=len(c)+len(d):return None
 return s[len(c):len(s)-len(d)]
def render(t,q,value):return (q.indent if t[4] is None else t[4])+value+t[5]

def base_lp(ds,K=4):
 # Full raw objective. Compute ordinary causal WB on earlier complete documents, then add the current doc.
 B=collections.defaultdict(collections.Counter);tot=collections.Counter();res=[];line=[]
 for doc in ds:
  h=[256]*K;upd=collections.defaultdict(collections.Counter);s=0.
  for x in doc:
   p=(B[()][x]+.5)/(tot[()]+128);upd[()][x]+=1
   for j in range(1,K+1):
    key=tuple(h[-j:]);z=B.get(key)
    if z:p=(z[x]+len(z)*p)/(tot[key]+len(z))
    upd[key][x]+=1
   h=(h+[x])[-K:];s+=math.log(p)
   if x==10:res.append(s);s=0.
  if doc and not doc.endswith(b'\n'):res.append(s)
  for k,c in upd.items():B[k].update(c);tot[k]+=sum(c.values())
 return res,B
def interval(keys,s):
 if not s:return 0,len(keys)
 x=bytearray(s)
 while x and x[-1]==255:x.pop()
 hi=len(keys)
 if x:x[-1]+=1;hi=bisect.bisect_left(keys,bytes(x))
 return bisect.bisect_left(keys,s),hi
def gain(n,hitlogs):
 if not n or not hitlogs:return (0.,0)
 import numpy as np
 h=-np.array(hitlogs);miss=n-len(h)
 def f(k):
  if not k:return 0.
  a=k/256;bo=math.log1p(-a);return miss*bo+float(np.logaddexp(bo,math.log(a)+h).sum())
 l=0;r=255
 while l<r:
  j=(l+r)//2
  if f(j+1)>f(j):l=j+1
  else:r=j
 return f(l),l
def eval_programs(R,Docs,E,base):
 seq=sorted(range(len(R)),key=lambda i:R[i].body);names=[R[i].body for i in seq];Q={};best={};ranked=[]
 W=collections.defaultdict(list)
 for t in E:W[t[:2]].append(t)
 for (wp,sep),TT in W.items():
  a,b=interval(names,wp);M=collections.defaultdict(list);last=collections.defaultdict(list)
  for i in seq[a:b]:
   r=R[i];w=writeval(TT[0],r.body)
   if w is not None:
    k,v=w;M[r.doc,k].append((i,v));last[r.doc].append((i,v))
  for events in itertools.chain(M.values(),last.values()):events.sort()
  for t in TT:
   if t[2:4] not in Q:
    a,b=interval(names,t[2]);queries=[]
    for i in seq[a:b]:
     if i+1<len(R) and R[i].doc==R[i+1].doc:
      k=readkey(t,R[i].body)
      if k is not None:queries.append((i,k))
    Q[t[2:4]]=queries
   queries=Q[t[2:4]]
   for policy in (0,1,2): # true latest keyed, latest ignoring key, first keyed, strict antecedent
    n=0;hits=[];hq=set();hv=set();dd=set();potential=0;llraw=0.;active_out=[]
    for i,k in queries:
     q=R[i];ev=(last.get(q.doc) if policy==1 else M.get((q.doc,k)))
     if not ev:continue
     if policy==2:j=0 if ev[0][0]<i else -1
     else:j=bisect.bisect_left(ev,(i,b''))-1
     if j<0:continue
     n+=1;g=render(t,q,ev[j][1]);y=R[i+1].raw
     good=g==y if y.endswith(b'\n') else g.startswith(y)
     if good:hits.append(base[i+1]);hq.add(k);hv.add(g);dd.add(q.doc)
    raw,j=gain(n,hits);w=pack(t,j,policy);net=raw-8*math.log(2)*len(w)
    entry=dict(net=net,raw_gain=raw,wire=w.hex(),bytes=len(w),events=n,hits=len(hits),distinct_keys=len(hq),distinct_out=len(hv),doc_hits=len(dd),rate=j)
    for rid in ((str(policy),str(policy)+'/vary') if len(hq)>=2 and len(hv)>=2 else (str(policy),)):
     if rid not in best or entry['net']>best[rid]['net']:best[rid]=entry
    if policy==0:ranked.append((entry['net'],(wp,sep,t[2],t[3]),entry))
 return best,sorted(ranked,reverse=True,key=lambda e:e[0])[:12]
def fit(ds):
 t=time.perf_counter();R,D=rows(ds);E,V,n=witnesses(R,D);pr=time.perf_counter()-t;logs,B=base_lp(ds);assert len(logs)==len(R);base_s=time.perf_counter()-t-pr
 best,rank=eval_programs(R,D,E,logs)
 return dict(docs=len(ds),raw_bytes=sum(map(len,ds)),lines=len(R),candidate_witness_triples=n,proposed_shapes=len(E),witness_multikey=sum(len(v)>=2 for v in V.values()),n_contexts=len(B),initial_base_ll=math.fsum(logs),best=best,top=[{'shape_visible':list(map(repr,s)),'result':v} for _,s,v in rank],proposal_s=pr,base_s=base_s,eval_s=time.perf_counter()-t-pr-base_s)
