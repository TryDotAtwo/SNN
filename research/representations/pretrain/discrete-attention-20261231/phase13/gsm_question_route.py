"""Reusable arithmetic dataflow from raw observed computations, Q-only protocol.
No official GSM8K TEST. Exact integer lexical routes and robust program execution.
"""
import gzip,json,hashlib,math,time,sys,re,itertools
from fractions import Fraction
from collections import defaultdict,Counter
from gsm_question_plan import qnorm,lex_values
from gsm_raw_arithmetic import OPS,apply,render,uv,field
WORD=re.compile(rb'[A-Za-z_]+|[0-9]+|[^A-Za-z_0-9\s]')
FINAL=re.compile(rb'(?<![0-9.,])[-+]?(?:[0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]+)?|[0-9]+(?:\.[0-9]+)?)\s*$')
def token(q):return tuple(WORD.findall(qnorm(q)))
def split(q):return int.from_bytes(hashlib.sha256(qnorm(q)).digest(),'big')%5
def canon_ref(x):return (x[0],str(x[1]) if x[0]=='c' else int(x[1]))
def refwire(r):
 t,v=r
 return bytes([('q','r','c').index(t)])+(field(str(v).encode()) if t=='c' else uv(v))
def shapewire(x):
 if isinstance(x,int):return b'l'+uv(x)
 i,a,b=x;return b'o'+bytes([i])+shapewire(a)+shapewire(b)
def tree_tuple(t):return t if isinstance(t,int) else (t[0],tree_tuple(t[1]),tree_tuple(t[2]))
def code(P):
 n,nodes=P
 out=uv(n)+uv(len(nodes))
 for shape,leaves in nodes:
  out+=shapewire(shape)+uv(len(leaves))
  for options in leaves:out+=uv(len(options))+b''.join(refwire(r) for r in options)
 return out
def canon(d):
 if d['nodes'] is None:return None
 nodes=[]
 for sh,ls in d['nodes']:
  opts=[]
  for refs in ls:
   r=tuple(sorted(set(canon_ref(x) for x in refs),key=lambda x:refwire(x)))
   m=min(map(lambda x:len(refwire(x)),r));r=tuple(x for x in r if len(refwire(x))==m)
   opts.append(r)
  nodes.append((tree_tuple(sh),tuple(opts)))
 # Exact liveness through union of all candidate earlier relations.
 live={len(nodes)-1};todo=list(live)
 while todo:
  j=todo.pop()
  for refs in nodes[j][1]:
   for typ,v in refs:
    if typ=='r' and v not in live:live.add(v);todo.append(v)
 rem={v:i for i,v in enumerate(sorted(live))}
 out=[]
 for j in sorted(live):
  sh,ls=nodes[j]
  out.append((sh,tuple(tuple((typ,rem[v]) if typ=='r' else (typ,v) for typ,v in rr) for rr in ls)))
 return len(d['qv']),tuple(out)
def signature(P):return P[0],tuple((sh,len(ls)) for sh,ls in P[1])
def intersect(A,B):
 if signature(A)!=signature(B):return None
 nodes=[]
 for (sh,x),(_,y) in zip(A[1],B[1]):
  leaves=[]
  for a,b in zip(x,y):
   q=tuple(sorted(set(a)&set(b),key=refwire))
   if not q:return None
   leaves.append(q)
  nodes.append((sh,tuple(leaves)))
 return A[0],tuple(nodes)
def result_tree(t,z):
 if isinstance(t,int):return z[t],False
 i,a,b=t;out=set();fail=False
 A,af=result_tree(a,z);B,bf=result_tree(b,z);fail=af or bf
 for x in A:
  for y in B:
   v=apply(OPS[i],x,y)
   if v is None:fail=True
   else:out.add(v)
 return out,fail
def eval_program(P,qs):
 # Preserve correlations of shared earlier producer values in explicit state.
 # Model's tied min-code alternatives remain, robust singleton output only.
 if P is None:return None
 states={()};invalid=False
 for sh,ls in P[1]:
  nxt=set()
  for st in states:
   z=[]
   for rr in ls:
    vv=set()
    for typ,v in rr:
     if typ=='q':
      if v>=len(qs):invalid=True;continue
      vv.add(qs[v])
     elif typ=='r':vv.add(st[v])
     else:vv.add(Fraction(v))
    z.append(vv)
   res,fail=result_tree(sh,z);invalid|=fail
   for v in res:nxt.add(st+(v,))
  states=nxt
  if not states:return None
  # Memory bound derived from number of actual reachable states; early
  # abstain once final singleton cannot be certified rather than choose a path.
  # Here unbounded exact reference; natural traces small. No guessed cutoff.
 vals={st[-1] for st in states}
 return next(iter(vals)) if not invalid and len(vals)==1 else None
def raw_targets(fname):
 out={}
 for line in open(fname,'rb'):
  z=json.loads(line);q=z['question'].encode();a=z['answer'].encode();m=FINAL.search(a)
  y=None
  if m:
   try:y=str(Fraction(m.group().strip().replace(b',',b'').decode()))
   except Exception:pass
  out[hashlib.sha256(q+b'\0'+a).hexdigest()]=(q,y)
 return out
def read_docs(trace,raw):
 all_=defaultdict(list)
 with gzip.open(trace,'rt') as f:
  for d in json.load(f):all_[d['doc']].append(d)
 target=raw_targets(raw);out=[]
 for ident,(q,y) in target.items():
  ds=all_.get(ident,[]);qs=lex_values(q);opts=[]
  if y is not None and split(q)!=0:
   for d in ds:
    if d['y']==y and d['nodes'] is not None:
     P=canon(d)
     if eval_program(P,qs)==Fraction(y):opts.append(P)
  best=None
  if opts:best=min(opts,key=lambda x:(len(code(x)),code(x)))
  out.append((ident,q,qs,y,best))
 return out
def merge_programs(D):
 # Deterministic greedy sharing by fixed shape and compatible exact references.
 # Intersect only if a shared program can reproduce every aligned example.
 groups=defaultdict(list);bank=[];which={}
 for ident,q,qs,y,P in sorted(D,key=lambda x:x[0]):
  if P is None:continue
  sig=signature(P);cand=[]
  for i in groups[sig]:
   M=intersect(bank[i],P)
   if M is None:continue
   saved=len(code(bank[i]))+len(code(P))-len(code(M))
   if saved>0:cand.append((saved,i,M))
  if cand:
   _,i,M=max(cand,key=lambda x:(x[0],-x[1]));bank[i]=M
  else:
   i=len(bank);bank.append(P);groups[sig].append(i)
  which[ident]=i
 # Verify all programs actually reproduce all donor outputs; merged reference
 # subsets preserve observed values, so failures imply a representation bug.
 assert all(eval_program(bank[which[ident]],qs)==Fraction(y) for ident,q,qs,y,P in D if ident in which)
 return bank,which
def learn_features(S):
 # Every recurring contiguous phrase, discovered with anti-monotone prefix/suffix.
 df=Counter()
 for x in S:df.update(set((a,) for a in x))
 allf=dict(df);cur={f for f,n in df.items() if n>=2};n=2
 while cur:
  c=Counter()
  for x in S:
   if len(x)<n:continue
   v=set()
   for i in range(len(x)-n+1):
    z=x[i:i+n]
    if z[:-1] in cur and z[1:] in cur:v.add(z)
   c.update(v)
  cur={f for f,k in c.items() if k>=2}
  for f in cur:allf[f]=c[f]
  n+=1
 return allf
class Router:
 def __init__(self,rows,features):
  self.rows=rows
  self.features=features
  self.w=[1+int(math.log2((len(rows)+1)/(n+1))) for _,n in features]
  self.ids={tuple(x):i for i,(x,n) in enumerate(features)}
  self.maxn=max(map(len,self.ids),default=1);self.posts=defaultdict(list);self.norms=[];self.bagnorm=[]
  for j,(_,ts,qc,y,p) in enumerate(rows):
   f=self.get(ts);self.norms.append(sum(self.w[i]**2 for i in f));self.bagnorm.append(sum(self.w[i]**2 for i in f if len(features[i][0])==1))
   for i in f:self.posts[i].append(j)
 def get(self,ts):
  z=set()
  for n in range(1,min(len(ts),self.maxn)+1):
   for j in range(len(ts)-n+1):
    i=self.ids.get(tuple(ts[j:j+n]))
    if i is not None:z.add(i)
  return z
 def rank(self,ts,bag=False,allowed=None):
  dot=defaultdict(int);F=self.get(ts);norm=self.bagnorm if bag else self.norms
  for i in F:
   if bag and len(self.features[i][0])!=1:continue
   w=self.w[i]**2
   for j in self.posts[i]:dot[j]+=w
  best=None;out=[]
  for j,d in dot.items():
   if allowed is not None and j not in allowed:continue
   if not norm[j]:continue
   r=(d*d,norm[j])
   if best is None or r[0]*best[1]>best[0]*r[1]:best=r;out=[j]
   elif r[0]*best[1]==best[0]*r[1]:out.append(j)
  return sorted(out)
def mode(vals):
 C=Counter(x for x in vals if x is not None)
 return min(C,key=lambda x:(-C[x],str(x))) if C else None
def get_simple(D):
 # nuisance count-only/copy/one-step arithmetic model trained for exact number,
 # no text or donor answer selection. Candidate arity induced by observed count.
 S=defaultdict(list)
 for _,q,qs,y,P in D:
  if y is not None:S[len(qs)].append((qs,Fraction(y)))
 out={}
 for n,V in S.items():
  cand=Counter()
  for qs,y in V:
   cand[('const',str(y))]+=1
   for i,a in enumerate(qs):
    if a==y:cand[('copy',i)]+=1
    for j,b in enumerate(qs):
     for oid in range(6):
      if apply(OPS[oid],a,b)==y:cand[('op',oid,i,j)]+=1
  out[n]=min(cand,key=lambda x:(-cand[x],repr(x)))
 return out
class Planner:
 def __init__(self,D):
  D=[x for x in D if x[3] is not None];self.bank,which=merge_programs(D)
  rows=[(ident,token(q),len(qs),y,which.get(ident,-1)) for ident,q,qs,y,P in D]
  feat=learn_features([x[1] for x in rows])
  self.features=sorted(feat.items());self.router=Router(rows,self.features);self.rows=rows
  self.simple=get_simple(D);self.majority=mode([Fraction(x[3]) for x in D]);self.eligible=defaultdict(set);self.allcount=defaultdict(set)
  for i,r in enumerate(rows):
   self.allcount[r[2]].add(i)
   if r[4]>=0:self.eligible[r[2]].add(i)
 def predict(self,q):
  ts=token(q);qs=lex_values(q);n=len(qs);R=self.router
  L=R.rank(ts);LB=R.rank(ts,bag=True);LC=R.rank(ts,allowed=self.allcount[n]);LP=R.rank(ts,allowed=self.eligible[n])
  def lit(ids):return mode([Fraction(self.rows[i][3]) for i in ids]) if ids else self.majority
  outputs={'majority':self.majority,'bag_literal':lit(LB),'order_literal':lit(L),'count_literal':lit(LC),'matched_program_donor_literal':lit(LP)}
  A=self.simple.get(n)
  if A is None:v=self.majority
  elif A[0]=='const':v=Fraction(A[1])
  elif A[0]=='copy':v=qs[A[1]]
  else:v=apply(OPS[A[1]],qs[A[2]],qs[A[3]])
  outputs['count_simple']=v
  ps=[];cache={}
  for j in LP:
   i=self.rows[j][4]
   if i not in cache:cache[i]=eval_program(self.bank[i],qs)
   ps.append(cache[i])
  pred=mode(ps)
  outputs['program_only']=pred;outputs['program_or_literal']=pred if pred is not None else outputs['order_literal']
  outputs['program_matched_fallback']=pred if pred is not None else outputs['matched_program_donor_literal']
  return outputs
 def pack(self):
  # JSON gzip checkpoint stores only normalized features/raw program representation,
  # no raw questions/answers. Token bytes hex, no dependence on fitting source.
  data={'format':'QP1','bank':self.bank,'rows':[(r[0],[x.hex() for x in r[1]],r[2],r[3],r[4]) for r in self.rows],
        'features':[([x.hex() for x in f],n) for f,n in self.features],'majority':str(self.majority),'simple':list(self.simple.items())}
  return gzip.compress(json.dumps(data,separators=(',',':'),sort_keys=True).encode(),mtime=0)
 @classmethod
 def unpack(cls,wire):
  d=json.loads(gzip.decompress(wire));assert d['format']=='QP1';z=cls.__new__(cls)
  z.bank=[(n,tuple((tree_tuple(sh),tuple(tuple(canon_ref(r) for r in rr) for rr in ls)) for sh,ls in nodes)) for n,nodes in d['bank']]
  z.rows=[(i,tuple(bytes.fromhex(x) for x in ts),n,y,p) for i,ts,n,y,p in d['rows']]
  z.features=[(tuple(bytes.fromhex(x) for x in f),n) for f,n in d['features']];z.router=Router(z.rows,z.features);z.majority=Fraction(d['majority']);z.simple=dict(d['simple']);z.eligible=defaultdict(set);z.allcount=defaultdict(set)
  for i,r in enumerate(z.rows):
   z.allcount[r[2]].add(i)
   if r[4]>=0:z.eligible[r[2]].add(i)
  return z
def run(trace,raw):
 t=time.perf_counter();D=read_docs(trace,raw);F=[x for x in D if split(x[1])!=0];V=[x for x in D if split(x[1])==0]
 print('split',len(F),len(V),'plans',sum(x[4] is not None for x in F),flush=True)
 M=Planner(F);w=M.pack();open('gsm_qplan.bin','wb').write(w);M=Planner.unpack(w)
 print('frozen',len(M.bank),len(M.features),len(w),hashlib.sha256(w).hexdigest(),flush=True)
 N=Counter();H=Counter();counts=Counter()
 for _,q,qs,y,P in V:
  o=M.predict(q);counts['eval']+=1;counts['unparsed_target']+=y is None
  for k,z in o.items():
   N[k]+=z is not None;H[k]+=y is not None and z==Fraction(y)
 result={'fit_docs':len(F),'dev_docs':len(V),'dev_target_unparsed':counts['unparsed_target'],'fit_plans':sum(x[4] is not None for x in F),'bank':len(M.bank),'features':len(M.features),'bytes':len(w),'sha256':hashlib.sha256(w).hexdigest(),'coverage':dict(N),'correct':dict(H),'seconds':time.perf_counter()-t}
 print(result);open('gsm_qplan_result.json','w').write(json.dumps(result,indent=2))
if __name__=='__main__':run(*sys.argv[1:])