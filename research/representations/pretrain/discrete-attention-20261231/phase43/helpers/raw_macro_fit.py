"""Finite code-priced structural discovery and exact joint gate/stop edit.
The generic support proposal is raw substring matching, not paired labels.
All emitted macro variables are latent; code and inference are separate.
"""
from raw_macro_core import *
from dataclasses import dataclass
from time import perf_counter

def uv(x):
 x=int(x)
 if x<0:raise ValueError("varuint")
 b=bytearray()
 while x>=128:b.append((x&127)|128);x>>=7
 b.append(x);return bytes(b)
def unuv(b,p):
 a=0;s=0;q=p
 while p<len(b):
  x=b[p];p+=1;a|=(x&127)<<s
  if x<128:
   if uv(a)!=b[q:p]:raise ValueError("noncanonical varuint")
   return a,p
  s+=7
 raise ValueError("truncated")
def opwire(o):
 if o[0]=="lit":return b"\0"+uv(len(o[1]))+o[1]
 if o[0]=="ref":return b"\1"+uv(o[1])
 if o[0]=="op":return b"\2"+uv(o[1])+uv(len(o[2]))+b"".join(map(uv,o[2]))
 raise ValueError("opcode")
def variable_count(ops):return max((o[1]+1 for o in ops if o[0]=="ref"),default=0)
def pack(ops,D,g,r):
 if not ops or D not in(16,256)or not 1<=g<D:raise ValueError("program/gate/precision")
 n=variable_count(ops);v=bool(n);flag=int(D==256)+2*int(v)
 if v and not 1<=r<=D:raise ValueError("positive stop")
 if D==16:rates=bytes([(g<<4)|(r%16 if v else 0)])
 else:rates=bytes([g]+([r%256]if v else []))
 return b"LMG1"+bytes([flag])+rates+uv(len(ops))+b"".join(map(opwire,ops))
def unpack(b,registry=DEFAULT):
 b=bytes(b)
 if b[:4]!=b"LMG1"or len(b)<7:raise ValueError("tag")
 z=b[4]
 if z>3:raise ValueError("mode")
 D=256 if z&1 else 16;has=bool(z&2);p=6
 if D==16:g=b[5]>>4;r=b[5]&15
 else:
  g=b[5];r=b[6]if has and len(b)>6 else 0;p+=int(has)
 if not has and r:raise ValueError("unused stop")
 if not r:r=D
 n,p=unuv(b,p);o=[]
 for _ in range(n):
  if p>=len(b):raise ValueError("truncated op")
  t=b[p];p+=1;x,p=unuv(b,p)
  if t==0:
   if not x or p+x>len(b):raise ValueError("literal")
   o.append(("lit",b[p:p+x]));p+=x
  elif t==1:o.append(("ref",x))
  elif t==2:
   if x not in registry:raise ValueError("unknown transform")
   n,p=unuv(b,p);args=[]
   for _ in range(n):q,p=unuv(b,p);args.append(q)
   o.append(("op",x,tuple(args)))
  else:raise ValueError("opcode")
 if p!=len(b)or bool(variable_count(o))!=has or pack(o,D,g,r)!=b:raise ValueError("canonical wire")
 # Validate actual first-use and typed bound operands.
 src=Finite({b"x":1});Macro(o,[src]*variable_count(o),registry)
 return tuple(o),D,g,r

def syntax_support(docs,cap,registry=DEFAULT,*,work_cap=None,mode="reused"):
 """Raw substrings only; exact all completely observed supported canonical
 syntax under cap if COMPLETE. Consecutive literals merged canonically;
 observed output of each first binding nonempty. Reused mode requires
 some second ref or op; literal mode matches one concrete nonempty atom.
 No guarantee about unsupported/censor-only or arbitrary new operations.
 """
 if mode not in ("reused","literal"):raise ValueError("support mode")
 candidates=set();support=defaultdict(set);L=Counter()
 def charge(key):
  L[key]+=1;L["work"]+=1
  if work_cap is not None and L["work"]>work_cap:raise ResourceRefusal("syntax generation budget")
 def size(ops):return len(pack(ops,16,1,1))
 try:
  for di,raw in enumerate(docs):
   raw=bytes(raw);n=len(raw)
   for st in range(n):
    if mode=="literal":
     for e in range(st+1,n+1):
      o=(("lit",raw[st:e]),);charge("literal_proposals")
      if size(o)>cap:break
      candidates.add(o);support[o].add(di)
     continue
    def visit(p,ops,vals,reuse):
     charge("syntax_states")
     if ops and reuse:candidates.add(ops);support[ops].add(di)
     # Minimum future descriptor expenditure, including first-use before
     # reuse if no existing bindings. The header count varint cannot shrink.
     cur=size(ops)if ops else 7
     need=0 if reuse else 2 if vals else 4
     if p==n or cap-cur<max(2,need):return
     def add(o,e,v,z):
      q=ops+(o,);charge("syntax_branches")
      if size(q)<=cap:visit(e,q,v,z)
     if not ops or ops[-1][0]!="lit":
      # Adjacent literals have one canonical merged spelling.
      for e in range(p+1,n+1):
       o=("lit",raw[p:e])
       if cur+len(opwire(o))>cap:break
       add(o,e,vals,reuse)
     for i,v in enumerate(vals):
      if raw.startswith(v,p):add(("ref",i),p+len(v),vals,True)
     for oid,(arity,fn)in sorted(registry.items()):
      for args in product(range(len(vals)),repeat=arity):
       o=("op",oid,args)
       if cur+len(opwire(o))>cap:continue
       v=bytes(fn(*(vals[i]for i in args)));charge("transforms")
       if not v:raise ValueError("total nonempty transform")
       if raw.startswith(v,p):add(o,p+len(v),vals,True)
     # Binding value is raw-observed, but learner only keeps syntax, not
     # any gold segmentation or assignment. Unknown lengths remain latent.
     o=("ref",len(vals));z=len(opwire(o))
     if cur+z+(0 if reuse else 2)<=cap:
      for e in range(p+1,n+1):add(o,e,vals+(raw[p:e],),reuse)
    visit(st,(),(),False)
 except ResourceRefusal:return sorted(candidates,key=lambda o:(-len(support[o]),size(o),b"".join(map(opwire,o)))),dict(L,complete=False)
 return sorted(candidates,key=lambda o:(-len(support[o]),size(o),b"".join(map(opwire,o)))),dict(L,complete=True)

@dataclass
class Fit:
 best:bytes
 score:F
 upper:F
 complete:bool
 counts:dict
 best_raw:F
 # exact trained graph law returned via bytes; no training raw in CP.

def fit(docs,base_rows,B,candidates,cap,*,modes=(16,256),registry=DEFAULT,rectangle_cap=None,chart_work_cap=None,time_cap=None):
 """Exact branch-and-bound over explicit candidate syntax and actual rate
 codec menu. Positive interval product bounds; no log-round decisions.
 If interrupted typed scope returns valid interval over all supplied
 candidate syntax. Caller charges support generation separately."""
 docs=tuple(map(bytes,docs));base_rows=tuple(tuple(map(F,p))for p in base_rows)
 if len(docs)!=len(base_rows):raise ValueError("docs")
 common=prod(prod(p)for p in base_rows)
 if common<=0:raise ValueError("full support")
 G=Geometric(B);seen={};meta=[];queue=[];L=Counter();best=F(1);best_wire=b"";best_raw=F(1)
 pending_uncompiled=0;start=perf_counter();candidates=tuple(candidates)
 def expired():return time_cap is not None and perf_counter()-start>=time_cap
 # Universal bound for any proper raw cylinder; baseline includes reset.
 universal=1/common
 def better(score,wire):
  return score>best or score==best and (len(wire),wire)<(len(best_wire),best_wire)
 def score_graph(A,g,r):
  L["point_eval"]+=1
  return prod(l.evaluate(g,r)for l in A)
 def accept(A,o,D,g,r,known=None):
  nonlocal best,best_wire,best_raw
  wire=pack(o,D,g,r);raw=score_graph(A,F(g,D),F(r,D))if known is None else known
  q=raw/F(1<<(8*len(wire)))
  if better(q,wire):best=q;best_wire=wire;best_raw=raw;L["improvements"]+=1
 def box(A,D,rect,nbytes):
  l,h,a,b=rect;L["rectangle_eval"]+=1
  return prod(x.upper(F(l,D),F(h,D),F(a,D),F(b,D))for x in A)/F(1<<(8*nbytes))
 # For all candidates compile the common observed lattice only once; stop
 # ticket varies symbolically. Expensive prep visible before optimization.
 for ci,o in enumerate(candidates):
  if expired():pending_uncompiled+=len(candidates)-ci;L["deferred_time"]+=len(candidates)-ci;break
  admitted=[D for D in modes if len(pack(o,D,1,1))<=cap]
  if not admitted:continue
  n=variable_count(o)
  m=Macro(o,[G]*n,registry,work_cap=chart_work_cap)
  try:A=tuple(Lattice.compile(d,p,m)for d,p in zip(docs,base_rows))
  except ResourceRefusal:
   pending_uncompiled+=1;L["deferred_chart"]+=1;continue
  L["compiled"]+=1
  for k,v in m.log.items():
   if k.startswith("peak_"):L[k]=max(L[k],v)
   else:L[k]+=v
  L["compiled_edges"]+=sum(sum(map(len,a.edges))for a in A)
  L["polynomial_terms"]+=sum(sum(len(P.c)for j,P in E)for a in A for E in a.edges)
  # Group only EXACT same entire observed factor signatures and same codec
  # metadata in this FIT; choosing cheaper observed-equivalent syntax
  # changes unseen law and is not claimed equivalent generally.
  for D in admitted:
   nbytes=len(pack(o,D,1,1));lo=1;hi=D-1;a=1 if n else D;b=D
   rect=(lo,hi,a,b);k=len(meta);meta.append((o,D,nbytes,A))
   # Midpoint feasible proposal, no claim of global optimality till bound.
   g=(lo+hi)//2;r=(a+b)//2;accept(A,o,D,g,r)
   ub=box(A,D,rect,nbytes)
   if ub>=best:heapq.heappush(queue,(-ub,k,rect))
   else:L["pruned_initial"]+=1
 cut=False;limit=rectangle_cap
 while queue:
  if expired()or limit is not None and L["split"]>=limit:cut=True;break
  neg,k,rect=heapq.heappop(queue);ub=-neg;o,D,nb,A=meta[k]
  if ub<best: # equality may affect canonical tie
   L["pruned"]+=1;continue
  l,h,a,b=rect
  if l==h and a==b:
   accept(A,o,D,l,a,ub*F(1<<(8*nb)));L["singleton"]+=1;continue
  # split by larger remaining integer domain; no statistical assumption.
  if h-l>=b-a:
   m=(l+h)//2;children=((l,m,a,b),(m+1,h,a,b))
  else:
   m=(a+b)//2;children=((l,h,a,m),(l,h,m+1,b))
  L["split"]+=1
  for q in children:
   x=box(A,D,q,nb)
   if x>=best:heapq.heappush(queue,(-x,k,q))
   else:L["pruned"]+=1
 upper=max(best,max((-z[0]for z in queue),default=best),universal if pending_uncompiled else best)
 L["seconds"]=perf_counter()-start;L["pending_nodes"]=len(queue);L["deferred_chart"]=pending_uncompiled;L["geometric_spelling_cache"]=len(G._p);L.update({k:v for k,v in G.log.items()})
 return Fit(best_wire,best,upper,not queue and not pending_uncompiled,dict(L),best_raw)

def score_wire(docs,base_rows,B,wire,registry=DEFAULT,moments=False):
 if not wire:return F(1),(F(0),)*4
 o,D,g,r=unpack(wire,registry);G=Geometric(B);M=Macro(o,[G]*variable_count(o),registry)
 a=F(1);C=[F(0)]*4
 for x,p in zip(docs,base_rows):
  L=Lattice.compile(x,p,M)
  if moments:z,c=L.evaluate(F(g,D),F(r,D),moments=True);C=[a+b for a,b in zip(C,c)]
  else:z=L.evaluate(F(g,D),F(r,D))
  a*=z
 return a,tuple(C)
