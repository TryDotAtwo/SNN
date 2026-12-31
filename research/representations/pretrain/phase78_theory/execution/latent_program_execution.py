"""Exact shared LVM1 payoff graph. VM semantics are supplied by PChart.
No access to raw data; caller supplies existing charts and frozen payoffs.
"""
from fractions import Fraction as F
import ctypes as C, math, sys, time

class Refuse(RuntimeError):pass
U32=(1<<32)-1
U64=(1<<64)-1
I=C.c_uint32;U=C.c_uint64;S=C.c_int32

def left(deadline):
 if deadline is None:return 0.
 r=deadline-time.monotonic()
 if r<=0:raise Refuse("deadline")
 return r

def check(cap):
 if type(cap) is not int or not 0<cap<=U64:raise ValueError("positive cap")
 return cap

class Graph:
 """Compile finite pure graph at fixed menu and *actual terminal payoff*.
 Repeated capture/position need not share if the true graph differs.
 """
 def __init__(self,menu,charts,payoffs=None,record_cap=U32-1,deadline=None):
  st=time.monotonic();self.menu=menu;self.charts=tuple(charts)
  check(record_cap)
  if not self.charts or any(c.menu is not menu for c in self.charts):raise ValueError("one actual PMenu")
  self.payoffs=tuple(None for c in self.charts)if payoffs is None else tuple(payoffs)
  if len(self.payoffs)!=len(self.charts):raise ValueError("payoffs")
  self.keys=tuple(menu.P.keys);self.ri={k:i for i,k in enumerate(self.keys)}
  self.options=tuple(tuple(menu.rows[k])for k in self.keys);self.arms=tuple(tuple(menu.arms[k])for k in self.keys)
  self.nodes=[];self.roots=[];self.height=[];intern={}
  self.source_nodes=0;self.source_edges=0;self.source_macs=0;self.shared_edges=0;self.shared_macs=0
  def node(sig,h):
   x=intern.get(sig)
   if x is not None:return x
   if len(self.nodes)>=U32-1 or len(self.nodes)+self.shared_edges>=record_cap:raise Refuse("graph records")
   intern[sig]=x=len(self.nodes);self.nodes.append(sig);self.height.append(h)
   return x
  for chart,payoff in zip(self.charts,self.payoffs):
   left(deadline)
   self.source_nodes+=len(chart.states);self.source_edges+=sum(len(e)for e in chart.edges)
   if self.source_nodes+self.source_edges>record_cap:raise Refuse("source records")
   term=chart._resolver(payoff);idmap={}
   def child(y):
    if isinstance(y,int):return idmap[y]
    p=term(y)
    if isinstance(p,float):raise ValueError("exact payoff")
    z=F(p)
    if z<0:raise ValueError("negative payoff")
    return node((None,z),0)
   for x in reversed(chart.order):
    r=self.ri[chart.keys[x]];a=self.arms[r];cc=tuple(child(chart.edges[x][v])for v in a)
    self.source_macs+=max(map(len,self.options[r]))
    if not cc:raise AssertionError("proper row has support")
    # All choices have sum1, so any tied or adaptive row is transparent.
    if all(v==cc[0]for v in cc):idmap[x]=cc[0]
    else:
     sig=(r,cc);old=intern.get(sig)
     if old is None:
      if len(self.nodes)+self.shared_edges+len(cc)+1>record_cap:raise Refuse("graph records")
      self.shared_edges+=len(cc);self.shared_macs+=max(map(len,self.options[r]))
      old=node(sig,1+max(self.height[j]for j in cc))
     idmap[x]=old
    if (len(idmap)&4095)==0:left(deadline)
   self.roots.append(child(chart.root))
  self.nodes=tuple(self.nodes);self.height=tuple(self.height);self.roots=tuple(self.roots)
  self.preparation_records=self.source_nodes+self.source_edges+len(self.nodes)+self.shared_edges
  self.prepare_seconds=time.monotonic()-st
 def choice(self,rows=None,adaptive=False):
  if rows is None:return (-1,)*len(self.keys)if adaptive else self.choice(self.menu.P.rows)
  if set(rows)!=set(self.keys):raise ValueError("row keys")
  out=[]
  for k,A in zip(self.keys,self.options):
   r=rows[k]
   if r is None and adaptive:out.append(-1)
   else:
    try:out.append(A.index(tuple(r)))
    except ValueError as e:raise ValueError("row outside offered menu")from e
  return tuple(out)
 def reference(self,choice,deadline=None):
  """Strong unchanged PChart evaluator, including actual shared row semantics."""
  R={k:(A if j<0 else (A[j],))for k,A,j in zip(self.keys,self.options,choice)}
  out=[]
  for c,p in zip(self.charts,self.payoffs):
   left(deadline)
   out.append(c.upper(R=R,payoff=p)if any(j<0 for j in choice)else c.value({k:A[0]for k,A in R.items()},payoff=p))
  return tuple(out)
 def exact(self,choice,deadline=None):
  """Shared rational graph fallback, valid for arbitrary row bit width."""
  V=[];D=self.menu.P.D
  maps=[{a:i for i,a in enumerate(A)}for A in self.arms]
  for r,cc in self.nodes:
   if r is None:V.append(cc)
   else:
    j=choice[r];rows=self.options[r]if j<0 else (self.options[r][j],)
    V.append(max(sum((F(t,D)*V[cc[maps[r][a]]]for a,t in row),F(0))for row in rows))
   if (len(V)&4095)==0:left(deadline)
  return tuple(V[j]for j in self.roots)
 def plan(self,requests):
  if type(requests)is not int or requests<1:raise ValueError("remaining score requests")
  # Equal-weight record-count proxy, NOT elapsed-time forecast.
  direct=requests*(self.source_nodes+self.source_macs)
  full=requests*(len(self.nodes)+self.shared_macs)+self.preparation_records
  return dict(requests=requests,source_records=self.source_nodes+self.source_edges,
   source_nodes=self.source_nodes,source_edges=self.source_edges,shared_nodes=len(self.nodes),
   shared_edges=self.shared_edges,source_full_terms=self.source_macs,shared_full_terms=self.shared_macs,
   direct_proxy=direct,shared_proxy=full,shared_admitted=full<direct)

class Stat(C.Structure):
 _fields_=[(s,U)for s in ("evaluated","changed","terms","initial_dirty","named_bytes","max_bits","root_values","complete")]

def library(path):
 L=C.CDLL(str(path));V=C.c_void_p
 P=lambda t:C.POINTER(t)
 L.ld_error.restype=C.c_char_p
 L.ld_new.restype=V
 L.ld_new.argtypes=[I,I,I,P(I),P(U),P(I),P(C.c_char_p),P(I),P(U),P(U),P(I),P(U),I,P(I),U,U,C.c_double]
 L.ld_free.argtypes=[V];L.ld_free.restype=None
 L.ld_run.argtypes=[V,P(S),C.c_double,P(Stat)];L.ld_run.restype=C.c_int
 L.ld_commit.argtypes=[V];L.ld_commit.restype=C.c_int
 L.ld_root.argtypes=[V,I,C.c_int,V,U,P(I)];L.ld_root.restype=U
 return L

def arr(T,vals):
 return (T*len(vals))(*vals)

class Native:
 """Exact dyadic integer chart. Initial successful score seeds execution
 cache (not model acceptance); later commit only changes execution cache."""
 def __init__(self,G,lib,memory,integer_bits,deadline=None):
  start=time.monotonic();self.G=G;self.L=lib if hasattr(lib,"ld_new")else library(lib)
  self.h=None;self.ready=False;self.available=False
  check(memory);check(integer_bits)
  if not 0<=G.menu.P.b<=63 or len(G.keys)>=U32 or len(G.roots)>=U32:raise Refuse("native width")
  self.b=G.menu.P.b
  U0=1
  for r,p in G.nodes:
   if r is None:
    x=p.denominator//math.gcd(U0,p.denominator)
    if U0.bit_length()+x.bit_length()-1>integer_bits:raise Refuse("terminal LCM")
    U0*=x
    if U0.bit_length()>integer_bits:raise Refuse("terminal LCM")
  self.den=U0
  if U0.bit_length()+self.b*max(G.height)>integer_bits:raise Refuse("export denominator bits")
  key=[];no=[0];children=[];terminal=[];hexbytes=0
  for r,p in G.nodes:
   if r is None:
    if p.numerator.bit_length()+(U0//p.denominator).bit_length()-1>integer_bits:raise Refuse("terminal numerator")
    x=p.numerator*(U0//p.denominator)
    z=format(x,"x").encode("ascii");hexbytes+=len(z)+1
    terminal.append(z);key.append(U32)
   else:key.append(r);children.extend(p);terminal.append(None)
   no.append(len(children))
  ro=[0];oo=[0];arms=[];ticket=[];arity=[]
  for A,rows in zip(G.arms,G.options):
   L={a:i for i,a in enumerate(A)};arity.append(len(L))
   if len(L)>=U32:raise Refuse("arm width")
   for row in rows:
    for a,t in row:arms.append(L[a]);ticket.append(t)
    oo.append(len(arms))
   ro.append(len(oo)-1)
  if len(oo)>=(1<<31)or max(len(children),len(arms))>U64:raise Refuse("offset width")
  # Native ABI named packet payload. Python lists, source charts and allocator
  # are accounted separately (not a hard process RSS budget).
  pb=4*(len(key)+len(children)+len(arity)+len(arms)+len(G.roots))+8*(len(no)+len(ro)+len(oo)+len(ticket))+C.sizeof(C.c_char_p)*len(terminal)+hexbytes
  if pb>=memory:raise Refuse("packet payload")
  self.packet_bytes=pb
  self.h=self.L.ld_new(len(key),len(ro)-1,self.b,arr(I,key),arr(U,no),arr(I,children),arr(C.c_char_p,terminal),arr(I,arity),arr(U,ro),arr(U,oo),arr(I,arms),arr(U,ticket),len(G.roots),arr(I,G.roots),memory-pb,integer_bits,left(deadline))
  if not self.h:raise Refuse(self.L.ld_error().decode())
  self.prepare_seconds=time.monotonic()-start
 def close(self):
  if self.h:self.L.ld_free(self.h);self.h=None
  self.available=False;self.ready=False
 def __del__(self):
  try:self.close()
  except Exception:pass
 def _read(self,j,deadline):
  height=I();left(deadline)
  n=self.L.ld_root(self.h,j,1,None,0,C.byref(height))
  if not n:raise Refuse(self.L.ld_error().decode())
  p=C.create_string_buffer(n)
  if self.L.ld_root(self.h,j,1,p,n,C.byref(height))!=n:raise Refuse("root export")
  return F(int(p.value,16),self.den<<(self.b*height.value))
 def run(self,choice,deadline=None,commit=False):
  self.available=False
  if not self.h:raise Refuse("closed")
  if len(choice)!=len(self.G.keys)or any(type(j)is not int or j < -1 or j>=len(A)for j,A in zip(choice,self.G.options)):raise ValueError("choice")
  now=time.monotonic();s=Stat()
  if not self.L.ld_run(self.h,arr(S,choice),left(deadline),C.byref(s)):
   raise Refuse(self.L.ld_error().decode())
  after=time.monotonic()
  out=tuple(self._read(j,deadline)for j in range(len(self.G.roots)))
  self.ready=True;self.available=True
  if commit:self.commit()
  return out,dict(**{k:int(getattr(s,k))for k,_ in s._fields_},packet_bytes=self.packet_bytes,
    compute_seconds=after-now,export_seconds=time.monotonic()-after)
 def score(self,rows=None,deadline=None,commit=False):
  return self.run(self.G.choice(rows),deadline,commit)
 def upper(self,rows=None,deadline=None,commit=False):
  return self.run(self.G.choice(rows,True),deadline,commit)
 def commit(self):
  if not self.available or not self.h or not self.L.ld_commit(self.h):
   raise Refuse("no candidate")
  self.available=False

class Adaptive:
 """Resource selector for already-prepared PCharts. If repeated score
 horizon does not repay the named shared-work proxy, use original evaluator.
 Native refusal releases cache before exact fallback. No wall guarantee."""
 def __init__(self,menu,charts,requests,lib,memory,integer_bits,record_cap=U32-1,payoffs=None,deadline=None):
  self.menu=menu;self.charts=tuple(charts);self.payoffs=tuple(None for _ in self.charts)if payoffs is None else tuple(payoffs)
  if len(self.charts)!=len(self.payoffs)or not self.charts or any(c.menu is not menu for c in self.charts):raise ValueError("chart scope")
  self.native=None;self.G=None;self.refusal=None;start=time.monotonic();self.plan=None
  if type(requests)is not int or requests<1:raise ValueError("requests")
  if requests>1:
   try:
    self.G=Graph(menu,self.charts,self.payoffs,record_cap,deadline)
    self.plan=self.G.plan(requests)
    if self.plan["shared_admitted"]:
     self.native=Native(self.G,lib,memory,integer_bits,deadline)
   except (Refuse,OSError)as e:
    self.refusal=str(e)
    if self.native:self.native.close()
    self.native=None
  self.prepare_seconds=time.monotonic()-start
 def _direct(self,rows,adaptive,deadline):
  if rows is None:rows={k:None for k in self.menu.P.keys}if adaptive else self.menu.P.rows
  if set(rows)!=set(self.menu.P.keys):raise ValueError("row keys")
  R={}
  for k in self.menu.P.keys:
   v=rows[k];A=self.menu.rows[k]
   if adaptive and v is None:R[k]=A
   else:
    v=tuple(v)
    if v not in A:raise ValueError("row outside offered menu")
    R[k]=(v,)
  out=[]
  for c,p in zip(self.charts,self.payoffs):
   left(deadline)
   out.append(c.upper(R=R,payoff=p)if adaptive else c.value({k:A[0]for k,A in R.items()},payoff=p))
  return tuple(out)
 def score(self,rows=None,deadline=None,commit=False,adaptive=False):
  st=time.monotonic()
  if self.native:
   try:
    out,meta=self.native.run(self.G.choice(rows,adaptive),deadline,commit)
    return out,dict(route="native",**meta)
   except Refuse as e:
    self.refusal=str(e);self.native.close();self.native=None
  out=self._direct(rows,adaptive,deadline)
  return out,dict(route="direct",seconds=time.monotonic()-st,refusal=self.refusal)


class PackedEndpoints:
 """One scalar GMP circuit for *all* actual endpoint laws. Unlike scalar
 adaptive max, packing is valid only for fixed shared row choices."""
 def __init__(self,menu,charts,lib,memory,integer_bits,record_cap=U32-1,deadline=None,build_native=True):
  st=time.monotonic();self.menu=menu;self.charts=tuple(charts)
  if not self.charts or any(c.stop or c.menu is not menu for c in self.charts):raise ValueError("endpoint chart scope")
  check(integer_bits);check(memory)
  H=max(c.caps.fuel for c in self.charts)
  self.B=1+menu.P.b*H
  # Only actual terminal lengths, no dense allocation by maximum length.
  E=set()
  for c in self.charts:
   left(deadline)
   def terminal(a):
    if not isinstance(a,int)and a.length>=0:E.add(a.length)
   terminal(c.root)
   for row in c.edges:
    for a in row.values():terminal(a)
  self.ends=tuple(sorted(E));self.at={j:i for i,j in enumerate(self.ends)}
  if not self.ends:self.B=1
  self.bits_bound=max(1,self.B*len(self.ends))
  # Check before constructing any huge field integer; no arbitrary
  # output-length or fuel threshold.
  if self.bits_bound>integer_bits or (self.bits_bound+7)//8>memory:raise Refuse("endpoint packing width")
  def payoff(j):return 1<<(self.B*self.at[j])
  self.G=Graph(menu,self.charts,(payoff,)*len(self.charts),record_cap,deadline)
  self.N=None;self.mask=(1<<self.B)-1
  if build_native:self.attach(lib,memory,integer_bits,deadline)
  self.prepare_seconds=time.monotonic()-st
 def attach(self,lib,memory,integer_bits,deadline=None):
  if self.N is not None:raise ValueError("already attached")
  self.N=Native(self.G,lib,memory,integer_bits,deadline)
 def score(self,rows=None,deadline=None,commit=False):
  if self.N is None:raise Refuse("native endpoint not attached")
  now=time.monotonic();x,ms=self.N.score(rows,deadline,commit);out=[]
  for root,z in zip(self.G.roots,x):
   left(deadline)
   h=self.G.height[root];D=1<<(self.menu.P.b*h);v=z*D
   if v.denominator!=1:raise AssertionError("integer endpoint gauge")
   u=v.numerator;T={}
   for j in self.ends:
    p=u&self.mask;u>>=self.B
    if p:T[j]=F(p,D)
   if u or sum(T.values(),F(0))>1:raise AssertionError("packed proper endpoint law")
   out.append(T)
  return tuple(out),dict(ms,fields=len(self.ends),field_bits=self.B,packed_bits_bound=self.bits_bound,full_seconds=time.monotonic()-now)
 def close(self):
  if self.N:self.N.close();self.N=None

class EndpointBank:
 """Exact endpoint interface. Forward PChart is default single-request
 route; for repeated scores attempt packed graph only if actual record and
 limb-count proxies justify it. These are not timing predictions."""
 def __init__(self,menu,charts,requests,lib,memory,integer_bits,record_cap=U32-1,deadline=None):
  st=time.monotonic();self.menu=menu;self.charts=tuple(charts);self.native=None;self.refusal=None;self.plan=None
  if not self.charts or any(c.stop or c.menu is not menu for c in self.charts):raise ValueError("endpoint chart scope")
  if type(requests)is not int or requests<1:raise ValueError("requests")
  if requests>1:
   try:
    P=PackedEndpoints(menu,self.charts,lib,memory,integer_bits,record_cap,deadline,False)
    plan=P.G.plan(requests)
    # Integer forward denominators are powers of D, so a direct scalar
    # operation needs at most one field's worth of limbs; output histogram
    # sums and gcd have extra costs not predicted by this coarse proxy.
    base_limbs=(P.B+63)//64;packed_limbs=(P.bits_bound+63)//64
    plan.update(field_bits=P.B,fields=len(P.ends),packed_bits_bound=P.bits_bound,
      direct_limb_proxy=plan["direct_proxy"]*base_limbs,
      packed_limb_proxy=plan["shared_proxy"]*packed_limbs)
    self.plan=plan
    if plan["shared_admitted"]and plan["packed_limb_proxy"]<plan["direct_limb_proxy"]:
     P.attach(lib,memory,integer_bits,deadline);self.native=P
    else:P.close()
   except (Refuse,OSError)as e:self.refusal=str(e)
  self.prepare_seconds=time.monotonic()-st
 def score(self,rows=None,deadline=None,commit=False):
  st=time.monotonic();R=self.menu.P.rows if rows is None else rows
  if set(R)!=set(self.menu.P.keys)or any(tuple(R[k])not in self.menu.rows[k]for k in self.menu.P.keys):raise ValueError("row outside offered menu")
  if self.native:
   try:
    out,meta=self.native.score(R,deadline,commit)
    return out,dict(route="packed",**meta)
   except Refuse as e:self.refusal=str(e);self.native.close();self.native=None
  out=[]
  for c in self.charts:
   left(deadline);out.append(c.endpoint_vector(R))
  return tuple(out),dict(route="direct_forward",seconds=time.monotonic()-st,refusal=self.refusal)
