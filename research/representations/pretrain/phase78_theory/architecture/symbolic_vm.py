"""Exact all-input fixed-fuel LVM1 semantic equivalence by symbolic
trace constraints and squared-output-law Gram contraction.
No raw corpus or declared operand labels.
"""
from latent_program import *
from itertools import product
from dataclasses import dataclass
from collections import defaultdict

FULL=(1<<256)-1
def bit(c):return 1<<c
def var(i):return -i-1
def index(x):return -x-1
def mask_values(m):
 while m:
  q=m&-m;yield q.bit_length()-1;m-=q

def constrain(D,i,m,alphabet):
 R=dict(D);m&=R.get(i,alphabet)
 if not m:return None
 if m==alphabet:R.pop(i,None)
 else:R[i]=m
 return tuple(sorted(R.items()))

def constant_set(P):
 return {P.fallback}|{last for q,last in P.keys if 0<=last<256}|{a.arg for row in P.rows.values()for a,t in row if a.kind==EMIT}

def static_bound(P,root,meter):
 """Per-slot maximum READ count over overapproximating control paths,
 no assumptions about actual input-dependent row reachability.
 End-seek may occur in any reachable row; only matters if read count>0."""
 if any(P.coeff):raise ValueError("unbounded input-dependent fuel")
 if not 0<=root<len(P.roots):raise ValueError("root")
 A=[tuple(sorted({a for (q,last),row in P.rows.items()if q==i for a,t in row}))for i in range(P.K)]
 S={P.roots[root]};Q=list(S)
 while Q:
  q=Q.pop()
  for a in A[q]:
   if a.kind!=HALT and a.dst not in S:S.add(a.dst);Q.append(a.dst)
 # Fixed H; maximum number of read instructions on any prefix path.
 V={q:(0,)*P.R for q in S}
 for _ in range(P.base):
  W={}
  for q in S:
   r=[0]*P.R
   for a in A[q]:
    meter.charge("read_bound_actions")
    if a.kind==HALT:continue
    v=V[a.dst]
    for j,x in enumerate(v):r[j]=max(r[j],x+int(a.kind in (READ_F,READ_B)and a.arg==j))
   W[q]=tuple(r)
  V=W
 end={a.arg for q in S for a in A[q]if a.kind==SEEK_B}
 return V[P.roots[root]],end

def profile_info(P,root,Q,other,BP,BQ,R,meter):
 d=[0]*R;tail=[False]*R
 for M,r,B in ((P,root,BP),(Q,other,BQ)):
  A,E=static_bound(M,r,meter)
  for j,k in enumerate(B):
   if isinstance(k,int):
    n=A[j];d[k]=max(d[k],n);tail[k]|=bool(n and j in E)
 # Prefix-only path cannot touch beyond first d reads; if end seek
 # possible retain both d edges and a long sentinel length 2d+1.
 return tuple((2*n+1 if b else n)if n else 0 for n,b in zip(d,tail)),tuple(tail)
def profile_bounds(P,root,Q,other,BP,BQ,R,meter):return profile_info(P,root,Q,other,BP,BQ,R,meter)[0]

@dataclass(frozen=True)
class VWord:
 symbols:tuple
 length_var:int
 cap:int

def symbolic_profile(lengths,bounds):
 V=[];a=0;D={}
 for n,b in zip(lengths,bounds):
  k=b if n is None else n
  w=tuple(var(j)for j in range(a,a+k));a+=k
  if n is None:
   D[a]=(1<<(b+1))-1;V.append(VWord(w,a,b));a+=1
  else:V.append(w)
 return tuple(V),D

def realize_words(V,pins,alphabet):
 c=next(mask_values(alphabet));out=[]
 for w in V:
  if isinstance(w,VWord):w=w.symbols[:pins.get(w.length_var,0)]
  out.append(bytes(pins.get(index(j),c)for j in w))
 return tuple(out)

def bindings(P,B,R):
 if B is None:B=tuple(range(P.R))
 B=tuple(b""if x is None else x for x in B)
 if len(B)!=P.R or any(not isinstance(x,(int,bytes))or isinstance(x,bool)or isinstance(x,int)and not 0<=x<R for x in B):raise ValueError("binding")
 return B
def symbolic_words(lengths):
 V=[];a=0
 for n in lengths:
  V.append(tuple(var(j)for j in range(a,a+n)));a+=n
 return tuple(V)
def bound_words(V,B):
 return tuple(V[x]if isinstance(x,int)else tuple(x)for x in B)
def concrete_binding(V,B):
 return tuple(V[x]if isinstance(x,int)else x for x in B)

def liveness(P,meter):
 """Backward finite-fuel semantic dataflow (overapprox actual rows).
 Last/old cursor values not needed by any possible future client can
 be canonicalized before symbolic state merge."""
 H=P.base;K=P.K;cells=(H+1)*K
 cap=meter.limits.get("liveness_cells")
 if cap is not None and meter.count["liveness_cells"]+cells>cap:return None
 meter.charge("liveness_cells",cells)
 A=[tuple({a for (r,last),row in P.rows.items()if r==q for a,t in row})for q in range(K)]
 overrides={q for q,last in P.keys if last!=DEFAULT}
 V=[tuple((False,0)for _ in range(K))]
 for _ in range(H):
  O=[]
  for q in range(K):
   z=q in overrides;c=0
   for a in A[q]:
    meter.charge("liveness_actions")
    if a.kind==HALT:continue
    l,p=V[-1][a.dst]
    if a.kind in (READ_F,READ_B):p|=bit(a.arg)
    else:
     z|=l or a.kind==LAST
     if a.kind in (SEEK_F,SEEK_B):p&=~bit(a.arg)
    c|=p
   O.append((z,c))
  V.append(tuple(O))
 return tuple(V)

def cube_merge(groups,alphabet,domains,meter):
 """Equivariance-independent exact disjoint indicator unions.
 Same coefficient, same other unary constraints, disjoint masks:
 c*1_A+c*1_B=c*1_{A union B}. Arbitrary overlap never discarded."""
 out={}
 for key,cubes in groups.items():
  if len(cubes)>1:
   ids=tuple(sorted({i for D in cubes for i,m in D}))
   for i in ids:
    if len(cubes)<2:break
    base=domains.get(i,alphabet);G=defaultdict(list)
    for D,c in cubes.items():
     r=tuple((j,m)for j,m in D if j!=i);m=dict(D).get(i,base)
     G[r,c].append(m)
    C=defaultdict(F)
    for (r,c),A in G.items():
     M=[]
     for m in sorted(A):
      for k,v in enumerate(M):
       meter.charge("cube_merge_checks")
       if not m&v:M[k]=v|m;break
      else:M.append(m)
     for m in M:
      D=r if m==base else tuple(sorted(r+((i,m),)))
      C[D]+=c
    cubes={D:c for D,c in C.items()if c}
  out[key]=cubes
 return out

def merge_states(A,alphabet,domains,meter):
 G=defaultdict(dict)
 for s,c in A.items():G[s[:-1]][s[-1]]=c
 Q=cube_merge(G,alphabet,domains,meter)
 return {key+(D,):v for key,C in Q.items()for D,v in C.items()if v}

def merge_terms(T,alphabet,domains,meter):
 G=defaultdict(dict)
 for (D,w),c in T.items():G[w][D]=c
 Q=cube_merge(G,alphabet,domains,meter)
 return {(D,w):v for w,C in Q.items()for D,v in C.items()if v}

@dataclass(frozen=True)
class Marked:
 """Positive expectation semiring coefficient: mass and unnormalized
 path occurrence counts. Used by stochastic channel composition."""
 mass:F
 counts:tuple=()
 @staticmethod
 def make(p,C):return Marked(F(p),tuple(sorted(((k,F(v))for k,v in C.items()if v),key=lambda z:repr(z[0]))))
 def __bool__(self):return bool(self.mass)
 def __add__(self,other):
  if other==0:return self
  if not isinstance(other,Marked):return NotImplemented
  C=defaultdict(F,dict(self.counts))
  for k,v in other.counts:C[k]+=v
  return Marked.make(self.mass+other.mass,C)
 def __radd__(self,other):return self.__add__(other)
 def __mul__(self,q):
  if isinstance(q,Marked):
   C=defaultdict(F)
   for k,v in self.counts:C[k]+=v*q.mass
   for k,v in q.counts:C[k]+=v*self.mass
   return Marked.make(self.mass*q.mass,C)
  q=F(q);return Marked(self.mass*q,tuple((k,v*q)for k,v in self.counts if v*q))
 def __rmul__(self,q):return self.__mul__(q)
 def mark(self,k):
  C=defaultdict(F,dict(self.counts));C[k]+=self.mass
  return Marked.make(self.mass,C)

class Symbolic:
 """Exact finite signed-series terms: rational weight times indicator
 of unary input-byte domains, emitting word of literal/position symbols.
 Shared identical execution-prefix states merge."""
 def __init__(self,P,root,words,alphabet,meter,domains=None,live=None,compress=True,initial_domains=(),mark_namespace=None):
  if any(P.coeff):raise ValueError("fixed fuel only")
  self.P=P;self.root=root;self.words=words;self.alphabet=alphabet;self.meter=meter;domains={}if domains is None else domains
  if not alphabet:raise ValueError("nonempty alphabet")
  self.over={}
  for q in range(P.K):
   keys=tuple(last for r,last in P.keys if r==q and 0<=last<256)
   self.over[q]=(keys,alphabet&~sum(bit(c)for c in keys))
  T=defaultdict(F)
  # q, last symbolic byte/EOF, cursor vector, accumulated output, domains
  L={(P.roots[root],BOS,(0,)*P.R,(),tuple(initial_domains)):F(1)if mark_namespace is None else Marked(F(1))}
  def finish(w,D,m):
   if not w:w=(P.fallback,)
   R=dict(D);v=[]
   for c in w:
    if c<0:
     z=R.get(index(c),alphabet)
     if z.bit_count()==1:c=z.bit_length()-1
    v.append(c)
   k=D,tuple(v)
   if k not in T:meter.charge("symbolic_terms")
   T[k]+=m
  for f in range(P.base,0,-1):
   A=defaultdict(F)
   for (q,last,ptr,w,D),mass in L.items():
    meter.charge("symbolic_state_visits")
    if last>=0:choices=((P.key(q,last),D),)
    else:
     keys,other=self.over[q];j=index(last);choices=[]
     for c in keys:
      R=constrain(D,j,bit(c),alphabet)
      if R is not None:choices.append(((q,c),R))
     R=constrain(D,j,other,alphabet)
     if R is not None:choices.append(((q,DEFAULT),R))
    for k,R in choices:
     meter.charge("symbolic_row_branches")
     for a,t in P.rows[k]:
      meter.charge("symbolic_transitions");m=mass*F(t,P.D)
      if mark_namespace is not None:m=m.mark((mark_namespace,k,a))
      j=a.arg;c=None;l=last;p=ptr;k0=a.kind
      if k0==HALT:finish(w,R,m);continue
      cases=[]
      if k0 in (READ_F,READ_B,SEEK_F,SEEK_B):
       z=list(ptr);n=z[j];x=words[j]
       if isinstance(x,VWord):
        # No end seek on integrated slot by static certificate.
        if k0==SEEK_B:raise AssertionError("variable length end seek")
        if k0==READ_F:
         B=domains[x.length_var];short=B&((1<<(n+1))-1);long=B&~short
         for Dm,success in ((long,True),(short,False)):
          H=constrain(R,x.length_var,Dm,B)
          if H is None:continue
          p0=list(ptr)
          if success:l0=x.symbols[n];p0[j]=n+1
          else:l0=EOF
          cases.append((l0,tuple(p0),H,None));meter.charge("symbolic_length_branches")
        elif k0==READ_B:
         if n>0:l=x.symbols[n-1];z[j]=n-1
         else:l=EOF
        else:z[j]=0
        if k0!=READ_F:cases.append((l,tuple(z),R,None))
       else:
        if k0==READ_F:
         if n<len(x):l=x[n];z[j]=n+1
         else:l=EOF
        elif k0==READ_B:
         if n>0:l=x[n-1];z[j]=n-1
         else:l=EOF
        elif k0==SEEK_F:z[j]=0
        else:z[j]=len(x)
        cases.append((l,tuple(z),R,None))
      else:
       if k0==EMIT:c=j
       elif k0==LAST:c=last if last<256 else P.fallback
       cases.append((l,p,R,c))
      for l,p,R0,c in cases:
       y=w if c is None else w+(c,)
       if f==1:finish(y,R0,m);continue
       if live is not None:
        ll,cc=live[f-1][a.dst]
        if not ll:l=BOS
        p=tuple(v if bit(j)&cc else 0 for j,v in enumerate(p))
       s=a.dst,l,p,y,R0
       if s not in A:meter.charge("symbolic_states")
       A[s]+=m
   L=merge_states(A,alphabet,domains,meter)if compress else A
   if not L:break
  self.terms=merge_terms(T,alphabet,domains,meter)if compress else {k:v for k,v in T.items()if v}

def difference(A,B):
 D=defaultdict(F,A)
 for k,v in B.items():D[k]-=v
 return {k:v for k,v in D.items()if v}

def participating(T):
 return tuple(sorted({i for D,w in T for i,m in D}|{index(c)for D,w in T for c in w if c<0}))

def evaluate(T,pins,alphabet,domains=None):
 """Concrete signed output law at full assignment of participating vars."""
 domains={}if domains is None else domains;d=next(mask_values(alphabet));V=defaultdict(F)
 def get(i):return pins.get(i,next(mask_values(domains.get(i,alphabet))))
 for (R,w),p in T.items():
  if any(not bit(get(i))&m for i,m in R):continue
  y=bytes(c if c>=0 else get(index(c))for c in w);V[y]+=p
 return {w:p for w,p in V.items()if p}

def pair_factor(X,Y,alphabet,domains=None):
 """Conjunction of two unary path domains and output equality.
 Exact independent-uniform count via disjoint equality components."""
 domains={}if domains is None else domains
 def base(i):return domains.get(i,alphabet)
 D,w=X;E,v=Y
 if len(w)!=len(v):return None
 R=dict(D)
 for i,m in E:
  R[i]=R.get(i,base(i))&m
  if not R[i]:return None
 parent={i:i for i in R}
 def find(i):
  if i not in parent:parent[i]=i;return i
  while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
  return i
 def union(i,j):
  a,b=find(i),find(j)
  if a!=b:parent[max(a,b)]=min(a,b)
 for a,b in zip(w,v):
  if a==b:continue
  if a>=0 and b>=0:return None
  if a<0 and b<0:union(index(a),index(b));continue
  if a>=0:a,b=b,a
  i=index(a);find(i);R[i]=R.get(i,base(i))&bit(b)
  if not R[i]:return None
 C=defaultdict(list)
 for i in tuple(parent):C[find(i)].append(i)
 Fct=[]
 for V in C.values():
  m=base(V[0])
  for i in V:m&=base(i)&R.get(i,base(i))
  if not m:return None
  if len(V)>1 or m!=base(V[0]):Fct.append((tuple(sorted(V)),m))
 return tuple(sorted(Fct))

class Gram:
 """Signed weighted sum of conjunction probabilities.
 E ||output difference||_2^2, exact nonnegative; zero iff universal
 equality on this independent finite input domain."""
 def __init__(self,T,alphabet,meter,domains=None):
  self.T=T;self.alphabet=alphabet;self.meter=meter;self.m=alphabet.bit_count();self.V=participating(T);self.domains={}if domains is None else dict(domains)
  self.sizes={i:self.domains.get(i,alphabet).bit_count()for i in self.V}
  G=defaultdict(list);Fct=defaultdict(F)
  for k,v in T.items():G[len(k[1])].append((k,v))
  for A in G.values():
   for i,(x,a)in enumerate(A):
    for j in range(i,len(A)):
     self.meter.charge("gram_pairs");y,b=A[j];z=pair_factor(x,y,alphabet,self.domains)
     if z is None:continue
     q=a*b*(1 if i==j else 2)
     if z not in Fct:self.meter.charge("gram_factor_records")
     Fct[z]+=q
  self.factors={k:v for k,v in Fct.items()if v}
 def value(self,pins=None):
  pins={}if pins is None else pins
  if any(not isinstance(c,int)or isinstance(c,bool)or c<0 or not bit(c)&self.domains.get(i,self.alphabet) for i,c in pins.items()):raise ValueError("pins")
  z=F(0);m=self.m
  for C,w in self.factors.items():
   self.meter.charge("gram_factor_evals");num=den=1
   for V,allowed in C:
    self.meter.charge("gram_component_evals")
    P={pins[i]for i in V if i in pins};free=tuple(i for i in V if i not in pins)
    if len(P)>1 or P and not bit(next(iter(P)))&allowed:num=0;break
    if not P:num*=allowed.bit_count()
    den*=prod(self.sizes[i]for i in free)
   if num:z+=w*F(num,den)
  if z<0:raise AssertionError("negative Gram")
  return z
 def witness(self,constants=None):
  """Sequential exact conditional expectation. Colors with identical
  membership in EVERY factor allowed mask are interchangeable before
  pinning; one unused representative per such class suffices."""
  pins={};A=self.alphabet
  if not self.value():return None
  masks=tuple(sorted({m for C in self.factors for V,m in C}|set(self.domains.values())|{A}));groups={}
  for i in self.V:
   base=self.domains.get(i,A)
   if base not in groups:
    C=[base]
    for m in masks:
     U=[]
     for c in C:
      self.meter.charge("witness_color_mask_visits")
      if c&m:U.append(c&m)
      if c&~m:U.append(c&~m)
     C=U
    groups[base]=tuple(C)
   used=set(pins.values());usedmask=sum(bit(c)for c in used);C={c for c in used if bit(c)&base}
   for G in groups[base]:
    f=G&~usedmask
    if f:C.add((f&-f).bit_length()-1)
   for c in sorted(C):
    self.meter.charge("witness_trials");pins[i]=c
    if self.value(pins)>0:break
   else:raise AssertionError("conditional expectation")
  D=evaluate(self.T,pins,A,self.domains)
  if not D:raise AssertionError("Gram witness")
  return pins,min(D),D[min(D)]

def direct(T,alphabet,meter,domains=None):
 V=participating(T);domains={}if domains is None else domains
 for a in product(*(tuple(mask_values(domains.get(i,alphabet)))for i in V)):
  meter.charge("direct_assignments");p=dict(zip(V,a));D=evaluate(T,p,alphabet,domains)
  meter.charge("direct_term_visits",len(T))
  if D:return p,min(D),D[min(D)]
 return None

def selector(T,alphabet,domains=None):
 """Named work proxy AFTER actual symbolic term construction.
 Both exact routes preserve semantics; no claimed wall optimum."""
 L=defaultdict(list)
 for D,w in T:L[len(w)].append(len(D)+len(w)+1)
 g=sum((len(A)+1)*sum(A)for A in L.values())
 d=sum(sum(A)for A in L.values());domains={}if domains is None else domains
 # Compare without materializing astronomical product domain size.
 q=d
 for i in participating(T):
  q*=domains.get(i,alphabet).bit_count()
  if q>=g:return "gram",None,g
 return "direct",q,g

def compare(P,root,Q,other,bindings_P=None,bindings_Q=None,external=None,alphabet=None,meter=None,route="auto",length_mode="hybrid",compress=True):
 """Universal fixed-fuel output-law equivalence on arbitrary input
 word lengths over declared finite byte alphabet. Optional aligned
 bindings (external slot or immutable literal word, None=empty).
 Caps return unresolved; exact different may precede witness if cap.
 """
 if route not in ("auto","gram","direct")or length_mode not in ("hybrid","profiles"):raise ValueError("route/length mode")
 meter=Meter()if meter is None else meter
 if any(P.coeff)or any(Q.coeff):return {"status":"unavailable","why":"input-dependent unbounded fuel","counts":dict(meter.count)}
 if alphabet is None:A=FULL
 else:
  C=set(alphabet)
  if any(not isinstance(c,int)or isinstance(c,bool)or not 0<=c<256 for c in C):raise ValueError("byte alphabet")
  A=sum(bit(c)for c in C)
 if not A:raise ValueError("byte alphabet")
 R=max(P.R,Q.R)if external is None else external
 if not isinstance(R,int)or isinstance(R,bool)or R<0:raise ValueError("external arity")
 BP=bindings(P,bindings_P,R);BQ=bindings(Q,bindings_Q,R)
 checked=0;stats=Counter();Bnd=None;total=None
 try:
  Bnd,Tail=profile_info(P,root,Q,other,BP,BQ,R,meter)
  LP=liveness(P,meter)if compress else None;LQ=LP if P.cp==Q.cp else liveness(Q,meter)if compress else None
  sym=tuple(i for i,n in enumerate(Bnd)if n and not Tail[i]and length_mode=="hybrid")
  total=prod((1 if i in sym else n+1)for i,n in enumerate(Bnd));concrete=prod(n+1 for n in Bnd)
  for length in product(*((None,)if i in sym else range(n+1)for i,n in enumerate(Bnd))):
   meter.charge("profiles");V,dom=symbolic_profile(length,Bnd)
   X=Symbolic(P,root,bound_words(V,BP),A,meter,dom,LP,compress);Y=Symbolic(Q,other,bound_words(V,BQ),A,meter,dom,LQ,compress)
   T=difference(X.terms,Y.terms)
   if compress:T=merge_terms(T,A,dom,meter)
   if not T:stats["term_identical"]+=1;checked+=1;continue
   r,_,_=selector(T,A,dom)if route=="auto"else (route,None,None);stats[r]+=1
   if r=="direct":W=direct(T,A,meter,dom);g=None
   else:
    G=Gram(T,A,meter,dom);g=G.value()
    if not g:W=None
    else:
     try:W=G.witness()
     except Refused:return {"status":"different","gram":g,"lengths":length,"witness_unresolved":True,"checked":checked,"profiles_total":total,"counts":dict(meter.count)}
   if W is not None:
    p,w,d=W
    X=realize_words(V,p,A)
    # Actual causal provider replay at one true witness.
    v=P.law(concrete_binding(X,BP),root).mass(w,"stop")-Q.law(concrete_binding(X,BQ),other).mass(w,"stop")
    if v!=d or not v:raise AssertionError("concrete semantic witness")
    return {"status":"different","inputs":X,"word":w,"difference":d,"gram":g,"lengths":tuple(map(len,X)),"checked":checked,"profiles_total":total,"concrete_profiles":concrete,"symbolic_length_slots":sym,"stats":dict(stats),"counts":dict(meter.count)}
   checked+=1
  return {"status":"equivalent","checked":checked,"profiles_total":total,"length_bounds":Bnd,"concrete_profiles":concrete,"symbolic_length_slots":sym,"stats":dict(stats),"counts":dict(meter.count)}
 except Refused:return {"status":"unresolved","checked":checked,"profiles_total":total,"length_bounds":Bnd,"stats":dict(stats),"counts":dict(meter.count)}

def semantic_arity(P,roots=None,meter=None,route="auto"):
 """Exact universal slot dependence at fixed fuel (output law only).
 'dead' proven irrelevant for all selected actual roots, 'essential'
 has distinguishing concrete witness or positive Gram, unresolved kept."""
 meter=Meter()if meter is None else meter
 R=tuple(range(len(P.roots)))if roots is None else tuple(roots)
 if not R:raise ValueError("roots")
 if any(P.coeff):return {"status":"unavailable","dead":(),"essential":(),"unresolved":tuple(range(P.R)),"why":"unbounded input-dependent fuel"}
 dead=[];essential=[];unknown=[];proof={}
 for j in range(P.R):
  B=tuple(b""if i==j else i for i in range(P.R));ok=True
  for r in R:
   z=compare(P,r,P,r,bindings_Q=B,external=P.R,meter=meter,route=route)
   proof[j,r]=z
   if z["status"]=="different":essential.append(j);ok=False;break
   if z["status"]!="equivalent":unknown.append(j);ok=False;break
  if ok:dead.append(j)
 return {"status":"exact"if not unknown else "unresolved","dead":tuple(dead),"essential":tuple(essential),"unresolved":tuple(unknown),"proofs":proof,"counts":dict(meter.count)}

def compact_semantic_slots(M,P,meter=None,route="auto"):
 """All actual clients are this LVM1 bank, no other capture observers.
 Remove proven semantically irrelevant raw capture values, even if
 program executes redundant reads. One virtual always-empty slot may
 remain for EOF read effect; exact fuel/trace semantics of replacement.
 """
 from latent_hazard import HModel,HA
 if M.R!=P.R or any(a.provider>len(P.roots)for row in M.rows.values()for a,t in row):raise ValueError("program bank")
 proof=semantic_arity(P,meter=meter,route=route);dead=set(proof["dead"])
 if not dead:return M,P,proof
 keep=[i for i in range(P.R)if i not in dead];mp={j:i for i,j in enumerate(keep)}
 virtual=len(keep)if any(a.kind in (READ_F,READ_B)and a.arg in dead for row in P.rows.values()for a,t in row)else None
 R=len(keep)+int(virtual is not None)
 def ins(a):
  if a.kind in (READ_F,READ_B):
   return Ins(a.kind,virtual if a.arg in dead else mp[a.arg],a.dst)
  if a.kind in (SEEK_F,SEEK_B):
   return Ins(JUMP,0,a.dst)if a.arg in dead else Ins(a.kind,mp[a.arg],a.dst)
  return a
 Q=Program(P.K,R,P.b,P.base,(0,)*R,P.fallback,P.roots,{k:tuple((ins(a),t)for a,t in row)for k,row in P.rows.items()})
 def arm(a):
  if a.effect in (1,2,4):
   e,j=(0,0)if a.slot in dead else (a.effect,mp[a.slot])
  else:e,j=a.effect,0
  return HA(a.dst,e,j,a.kind,a.duration,a.provider,a.gate)
 X=HModel(M.K,R,M.b,M.gates,{k:tuple((arm(a),t)for a,t in row)for k,row in M.rows.items()},M.hazards)
 proof["kept_map"]=mp;proof["virtual_empty_slot"]=virtual
 return X,Q,proof

def merge_equiv_roots(M,P,keep,drop,meter=None,route="auto"):
 """Exact raw behavior root sharing, not identical runtime/rare trace
 cost. Verify all actual input spellings before provider ID remap."""
 from latent_hazard import HModel,HA
 if M.R!=P.R or any(a.provider>len(P.roots)for row in M.rows.values()for a,t in row):raise ValueError("program bank")
 if not 0<=keep<len(P.roots)or not 0<=drop<len(P.roots)or keep==drop:raise ValueError("roots")
 z=compare(P,keep,P,drop,meter=meter,route=route)
 if z["status"]!="equivalent":return M,P,z
 R=[r for r in range(len(P.roots))if r!=drop];mp={r:i for i,r in enumerate(R)};mp[drop]=mp[keep]
 Q=Program(P.K,P.R,P.b,P.base,P.coeff,P.fallback,tuple(P.roots[r]for r in R),P.rows)
 def arm(a):
  return HA(a.dst,a.effect,a.slot,a.kind,a.duration,mp[a.provider-1]+1 if a.provider else 0,a.gate)
 X=HModel(M.K,M.R,M.b,M.gates,{k:tuple((arm(a),t)for a,t in row)for k,row in M.rows.items()},M.hazards)
 # Static unreachable state and unused capture projection after root
 # sharing, with all remaining actual clients still this bank.
 from program_cut import compact_dead_slots
 X,Q,info=compact_dead_slots(X,Q);z["root_map"]=mp;z["static_projection"]=info
 return X,Q,z
