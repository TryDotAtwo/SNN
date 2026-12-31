"""Lossless adaptive wire selection for actual factorized deterministic odds
graphs. Exact independent semantic component decomposition, RFA1 leaf
fallback, RFG1 general. No assumption arbitrary optimal codec is computable.
"""
from factorized_register_graph import *
import residual_raw as rfa
from time import perf_counter

def components(M):
 # All state dependencies and every multi-register factor couple components.
 # Sharing equal parameter VALUES across components does not couple states.
 n=len(M.regs);p=list(range(n))
 def find(x):
  while p[x]!=x:p[x]=p[p[x]];x=p[x]
  return x
 def join(a,b):
  a,b=find(a),find(b)
  if a!=b:p[max(a,b)]=min(a,b)
 for i,r in enumerate(M.regs):
  for q in r.rules:
   for a,b in q.tests:join(i,a)
 for f in M.factors:
  for a in f.regs[1:]:join(f.regs[0],a)
 D=defaultdict(list)
 for i in range(n):D[find(i)].append(i)
 return tuple(tuple(x)for x in sorted(D.values(),key=lambda x:x[0]))
def subgraph(M,A,static=()):
 J={a:i for i,a in enumerate(A)};R=[]
 for a in A:
  r=M.regs[a]
  R.append(Reg(r.K,r.start,r.default,tuple(Rule(q.symbol,tuple((J[x],y)for x,y in q.tests),q.op)for q in r.rules)))
 H=[]
 for f in M.factors:
  if f.regs and f.regs[0]in J:
   if any(x not in J for x in f.regs):raise ValueError('incomplete semantic component')
   H.append(Factor(tuple(J[x]for x in f.regs),f.default,f.cells))
 if any(f.regs for f in static):raise ValueError('static factor scope')
 return canonical(Graph(M.P,M.ops,M.tickets,tuple(R),tuple(H)+tuple(static)))
def unary_rfa(M):
 """Exact state/phase reward and transition conversion if semantically
 one register and within-byte odds independent of causal prefix. Test ALL
 prefixes, not absence of an encoded key (cancellations may allow conversion).
 """
 if M.P!=8 or len(M.regs)>1:return None
 if M.regs:
  r=M.regs[0];S=(r.start,)+tuple(s for s in range(r.K)if s!=r.start);I={s:i for i,s in enumerate(S)}
  T=tuple(tuple(I[M.ops[operation(M,0,(s,),x)][s]]for s in S)for x in range(256));Z=tuple((s,)for s in S);K=r.K
 else:
  K=1;T=((0,),)*256;Z=((),)
 H=[]
 for z in Z:
  P=[]
  for p in range(8):
   a,_=odds(M,z,p,0)
   for x in range(1,1<<p):
    if odds(M,z,p,x)[0]!=a:return None
   P.append((a.numerator,a.denominator))
  H.append(tuple(P))
 return rfa.pack(rfa.Model(K,T,tuple(H)))
def component_wire(M):
 # Component with no visible factors and no outside dependencies has no
 # effect on ANY future raw law; removing it entirely is exact.
 if not M.factors:return b''
 w=pack(M);z=unary_rfa(M)
 return w if z is None else min((w,z),key=lambda s:(len(s),s))
def bundle(P,W):
 A=tuple(x for x in W if x)
 if not A:return b''
 if len(A)==1:return A[0]
 return b'RFC1'+uv(P)+uv(len(A))+b''.join(uv(len(x))+x for x in A)

def encode(M,details=False):
 M=canonical(M);t=perf_counter();base=pack(M);S=components(M);static=tuple(f for f in M.factors if not f.regs);C=[(base,'monolithic RFG1')]
 if not S:C.append((component_wire(subgraph(M,(),static)),'phase/static component'))
 else:
  W=tuple(component_wire(subgraph(M,A))for A in S)
  C.append((bundle(M.P,W+((component_wire(subgraph(M,(),static)),)if static else())),'independent components + static'))
  if static:
   # Same-law placement of the entire static factor aggregate in each
   # component; actual charge, no cross-state change.
   for i,A in enumerate(S):C.append((bundle(M.P,W[:i]+(component_wire(subgraph(M,A,static)),)+W[i+1:]),'static combined '+str(i)))
 w,kind=min(C,key=lambda x:(len(x[0]),x[0]))
 d=dict(selected=kind,bytes=len(w),component_count=len(S),alternatives=[(name,len(v))for v,name in C],seconds=perf_counter()-t)
 return (w,d)if details else w

def merge(Ms,P):
 O=[];T=[NEUT];R=[];H=[]
 for m in Ms:
  m=validate(m)
  if m.P!=P:raise ValueError('component raw framing')
  o,r,t=len(O),len(R),len(T)-1;O.extend(m.ops);T.extend(m.tickets[1:])
  def ref(x):return NONE if x[0]==0 else (x[0]+t,x[1])
  for q in m.regs:R.append(Reg(q.K,q.start,q.default+o,tuple(Rule(u.symbol,tuple((a+r,b)for a,b in u.tests),u.op+o)for u in q.rules)))
  for f in m.factors:H.append(Factor(tuple(a+r for a in f.regs),ref(f.default),tuple((k,ref(x))for k,x in f.cells)))
 return canonical(Graph(P,tuple(O),tuple(T),tuple(R),tuple(H)))
def decode(w,P=8):
 if not w:return Graph(P,(),(NEUT,),(),())
 if w.startswith(b'RFG1'):return unpack(w,P)
 if w.startswith(b'RFA1'):return from_rfa(rfa.unpack(w))
 if not w.startswith(b'RFC1'):raise ValueError('unknown composite wire')
 i=4
 def u():
  nonlocal i
  j=i;s=n=0
  while True:
   if i>=len(w):raise ValueError('truncated composite')
   b=w[i];i+=1;n|=(b&127)<<s
   if b<128:break
   s+=7
  if w[j:i]!=uv(n):raise ValueError('noncanonical int')
  return n
 p=u();k=u();A=[]
 if k<2 or k>len(w):raise ValueError('component count')
 for _ in range(k):
  n=u()
  if not n or i+n>len(w):raise ValueError('component bytes')
  z=w[i:i+n];i+=n
  if z.startswith(b'RFC1'):raise ValueError('nested component framing')
  a=decode(z,p)
  if a.P!=p:raise ValueError('component framing')
  A.append(a)
 if i!=len(w):raise ValueError('tail')
 return merge(A,p)
def auto_paid(M,docs):return likelihood(M,docs)/F(1<<(8*len(encode(M))))

def op_select(M,parameters,docs,*,byte_cap,node_cap,query_cap,deadline=None,mode='auto'):
 start=perf_counter();docs=validate_docs(M,docs);R,S,L=all_edits(M,parameters,docs,node_cap=node_cap,query_cap=query_cap,deadline=deadline,mode=mode)
 z=encode(M)
 if len(z)>byte_cap:raise ValueError('incumbent cap')
 best=(R/F(1<<(8*len(z))),z,None);coded=0;t=perf_counter()
 for k,v in S.items():
  if deadline is not None and perf_counter()>=deadline:break
  w=encode(mutate_op(M,*k));coded+=1
  if len(w)>byte_cap:continue
  a=v/F(1<<(8*len(w)))
  if a>best[0]or a==best[0]and best[2]is not None and w<best[1]:
   if likelihood(decode(w,M.P),docs)/F(1<<(8*len(w)))!=a:raise ArithmeticError('portable op replay')
   best=(a,w,k)
 L.update(encoding_candidates=coded,encoding_seconds=perf_counter()-t,total_seconds=perf_counter()-start,priced_complete=L['complete']and coded==len(S))
 return best,L
def birth_select(M,candidates,docs,*,byte_cap,deadline=None):
 # Same-law representation choice can drop neutral regs or combine factors.
 # Use actual decoded bytes; no monotone partial-code assumption.
 t=perf_counter()
 if canonical(M)!=M:raise ValueError('canonical incumbent')
 docs=validate_docs(M,docs);old=[trace(M,d)for d in docs];B=prod((q for z,q in old),start=F(1));w=encode(M);n=len(M.regs)
 if len(w)>byte_cap:raise ValueError('incumbent cap')
 best=(B/F(1<<(8*len(w))),w,None);done=0;reuse=0;complete=True
 for j,C in enumerate(candidates):
  if deadline is not None and perf_counter()>=deadline:complete=False;break
  C=validate(C);w=encode(C);done+=1
  if C.P!=M.P:raise ValueError('same framing')
  if len(w)>byte_cap:continue
  if C.regs[:n]==M.regs and C.ops[:len(M.ops)]==M.ops and len(C.regs)>=n:
   q=F(1);reuse+=1
   for d,S in zip(docs,old):
    extra=tuple(r.start for r in C.regs[n:])
    for i,(x,b)in enumerate(zip(d.raw,d.base)):
     z=S[0][i]+extra;q*=blockratio(C,z,x,b)
     extra=tuple(C.ops[operation(C,k,z,x)][z[k]]for k in range(n,len(C.regs)))
  else:q=likelihood(C,docs)
  v=q/F(1<<(8*len(w)))
  if v>best[0]:
   if likelihood(decode(w,M.P),docs)/F(1<<(8*len(w)))!=v:raise ArithmeticError('portable architecture')
   best=(v,w,j)
 return best,dict(complete=complete,priced=done,reused_old_trace=reuse,seconds=perf_counter()-t)
def ticket_select(M,i,grid,docs,byte_cap,deadline=None):
 # Exact equal-ACTUAL-price subsequences; auto code nonmonotonic allowed.
 t=perf_counter()
 if canonical(M)!=M:raise ValueError('canonical incumbent')
 docs=validate_docs(M,docs);H=ticket_groups(M,i,docs)
 R=tuple(sorted(set(map(rat,grid))|{M.tickets[i]},key=lambda x:F(*x)));G=defaultdict(list);W={}
 for r in R:
  if deadline is not None and perf_counter()>=deadline:return None,dict(status='unresolved codec menu')
  w=encode(mutate_ticket(M,i,r));W[r]=w
  if len(w)<=byte_cap:G[len(w)].append(r)
 @lru_cache(None)
 def v(r):return ticket_product(H,r)
 best=None;complete=True
 for a,X in sorted(G.items()):
  lo=0;hi=len(X)-1
  while lo<hi:
   if deadline is not None and perf_counter()>=deadline:complete=False;break
   j=(lo+hi)//2
   if v(X[j+1])>v(X[j]):lo=j+1
   else:hi=j
  if not complete:break
  r=X[lo]
  if not any(m and n for (q,m,y),n in H.items()):r=min(X,key=lambda r:W[r])
  elif lo+1<len(X)and v(X[lo+1])==v(r)and W[X[lo+1]]<W[r]:r=X[lo+1]
  z=(v(r)/F(1<<(8*a)),W[r],r)
  if best is None or z[0]>best[0]or z[0]==best[0]and z[1]<best[1]:best=z
 return best,dict(complete=complete,actual_price_groups=len(G),exact_scored=v.cache_info().currsize,seconds=perf_counter()-t)
def factor_select(M,docs,regs,grid,*,byte_cap,node_cap,frontier_cap=None,deadline=None,prefix_sensitive=False):
 """General actual codec selection; partial code is NOT monotone when odds
 factors cancel or components recompile. Universal lower price0 used for
 incomplete branches, actual full wire price/cap only at complete leaf.
 Honest unknown frontier upper. """
 import heapq
 t=perf_counter()
 if canonical(M)!=M:raise ValueError('canonical incumbent')
 docs=validate_docs(M,docs);base=likelihood(M,docs);w=encode(M)
 if len(w)>byte_cap or node_cap<1:raise ValueError('incumbent/resource')
 best=(base/F(1<<(8*len(w))),w,())
 H=factor_groups(M,docs,regs,prefix_sensitive);P=tuple(sorted(set(map(rat,grid))|set(M.tickets)|{NEUT}))
 rows=[]
 for k,V in H.items():
  if deadline is not None and perf_counter()>=deadline:return best,dict(status='unresolved option compilation')
  O=tuple(sorted(((gain_group(V,r),r)for r in P),key=lambda z:(-z[0],z[1])));rows.append((k,O,max(x for x,r in O)))
 rows.sort(key=lambda z:(-z[2],z[0]));tail=[F(1)]*(len(rows)+1)
 for i in range(len(rows)-1,-1,-1):tail[i]=tail[i+1]*rows[i][2]
 Q=[];serial=0;nodes=pruned=leaves=0;drop=best[0]
 def put(i,A,R):
  nonlocal serial,pruned,drop,leaves
  # Code-free optimistic bound at partial. Never compare partial encoded
  # bytes to byte cap: a later cancelling factor may make OFF legal.
  U=base*R*tail[i]
  w=None
  if i==len(rows):
   w=encode(build_factor(M,regs,A));leaves+=1
   if len(w)>byte_cap:pruned+=1;return
   U/=F(1<<(8*len(w)))
  if U<=best[0]:pruned+=1;return
  if frontier_cap is not None and len(Q)>=frontier_cap:drop=max(drop,U);return
  heapq.heappush(Q,(-U,serial,i,A,R,w));serial+=1
 put(0,(),F(1))
 while Q and nodes<node_cap and (deadline is None or perf_counter()<deadline):
  U,_,i,A,R,w=heapq.heappop(Q);U=-U;nodes+=1
  if U<=best[0]:pruned+=1;continue
  if i==len(rows):
   if likelihood(decode(w,M.P),docs)/F(1<<(8*len(w)))!=U:raise ArithmeticError('auto factor decoded replay')
   best=(U,w,A);continue
  k,O,_=rows[i]
  for q,r in O:put(i+1,A+((k,r),),R*q)
 U=max(best[0],drop,max((-z[0]for z in Q),default=best[0]))
 return best,dict(status='complete'if not Q and drop<=best[0]else'unresolved frontier',upper=U,nodes=nodes,pruned=pruned,encoded_leaves=leaves,groups=len(rows),seconds=perf_counter()-t)

