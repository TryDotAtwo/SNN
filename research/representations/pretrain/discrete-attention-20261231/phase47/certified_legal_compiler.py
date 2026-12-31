"""Generic sufficient certificate for a learned prefix/slice grammar's legal domain.
No operator keywords or benchmark data. Reject unsupported certificates;
original semantics remain the fallback outside the certified domain.
"""
from nominal_grammar import read,wire,SliceRule,NominalGrammar
from rope_slice import literal,template,Rope
from pathlib import Path
from dataclasses import dataclass
import time,json,hashlib,zlib,lzma,resource
class Refusal(ValueError):pass
def require(ok,msg):
 if not ok:raise Refusal(msg)
def safe_output(T,O):
 return all(a[0]==1 or (a[1]<O.base and a[1] not in O.mobile) for a in T)
def is_full(a):
 return a[0]==1 and a[3:]==(0,0,1,0)
@dataclass
class Core:
 O:object
 unary:dict
 binary:dict
 def parse(self,x,canonical=False):
  # Unbracketed prefix language, maximal mobile leaf; parse from right to left.
  moving=(lambda t:t>=self.O.base) if canonical else (lambda t:t in self.O.mobile)
  stack=[];i=len(x)-1
  separators={s for s,R in self.binary.values()}
  while i>=0:
   t=x[i]
   if moving(t):
    j=i
    while j>=0 and moving(x[j]):j-=1
    stack.append(('E',literal(x[j+1:i+1])));i=j;continue
   if t in separators:stack.append(('S',t))
   elif t in self.unary:
    if not stack or stack[-1][0]!='E':return None
    a=stack.pop()[1];stack.append(('E',template(self.unary[t].out,[a])))
   elif t in self.binary:
    s,R=self.binary[t]
    if len(stack)<3 or stack[-1][0]!='E' or stack[-2]!=('S',s) or stack[-3][0]!='E':return None
    a=stack.pop()[1];stack.pop();b=stack.pop()[1];stack.append(('E',template(R.out,[a,b])))
   else:return None
   i-=1
  return stack[0][1] if len(stack)==1 and stack[0][0]=='E' else None
 def weight(self,t):
  if t in self.binary:return 1
  if t in {s for s,R in self.binary.values()}:return -1
  return 0
 def balanced(self,x):
  z=0
  for t in x:
   z+=self.weight(t)
   if z<0:return False
  return z==0
 def symbolic(self,P):
  # Every variable is one complete expression; only full reference/reversal
  # and fixed literal core templates allow this elementary symbolic proof.
  st=[];seps={s for s,R in self.binary.values()}
  for k,t in reversed(P):
   if k:st.append(('E',((1,t,0),)));continue
   if t in seps:st.append(('S',t));continue
   if t in self.unary:
    if not st or st[-1][0]!='E':return None
    a=st.pop()[1];z=flatten(self.unary[t].out,[a])
   elif t in self.binary:
    s,R=self.binary[t]
    if len(st)<3 or st[-1][0]!='E' or st[-2]!=('S',s) or st[-3][0]!='E':return None
    a=st.pop()[1];st.pop();b=st.pop()[1];z=flatten(R.out,[a,b])
   else:return None
   if z is None:return None
   st.append(('E',z))
  return st[0][1] if len(st)==1 and st[0][0]=='E' else None
def flatten(T,C):
 out=[]
 for a in T:
  if a[0]==0:out.append(a);continue
  if not is_full(a):return None
  z=C[a[1]]
  if a[2]:z=tuple((1,q[1],q[2]^1)if q[0] else q for q in reversed(z))
  out.extend(z)
 return tuple(out)
def core_extract(G):
 U={};B={};core=[]
 for R in G.R:
  P=R.src
  if len(P)==2 and P[0][0]==0 and P[1]==(1,0):
   t=P[0][1];require(t not in U,'duplicate unary core');U[t]=R;core.append(R)
  elif len(P)==4 and P[0][0]==0 and P[1]==(1,0) and P[2][0]==0 and P[3]==(1,1):
   t,s=P[0][1],P[2][1];require(t not in B,'duplicate binary core');B[t]=(s,R);core.append(R)
 require(bool(core),'no prefix core')
 seps={s for s,R in B.values()};roots=set(U)|set(B)
 require(not(set(U)&set(B)) and not(roots&seps),'ambiguous root or separator')
 require(all(0<=t<G.O.base and t not in G.O.mobile for t in roots|seps),'nonfixed syntax')
 require(G.copy,'no complete mobile-copy leaf')
 require(all(safe_output(R.out,G.O)for R in core),'non-equivariant literal output')
 return Core(G.O,U,B),tuple(core)
def ignored_split(core,R):
 P=R.src
 if not P or P[0][0] or P[0][1] not in core.binary:return False
 sep,base=core.binary[P[0][1]]
 idx=[i for i,a in enumerate(P)if a==(0,sep)]
 if len(idx)!=1:return False
 p=idx[0];L=P[1:p];Q=P[p+1:]
 if not L or not Q or not all(k for k,i in L+Q):return False
 # One retained side is exactly one successful child span; other side can
 # be split into several balanced spans only when erased by the core rule.
 for retained,vars in ((0,L),(1,Q)):
  if len(vars)!=1:continue
  if any(a[0] and a[1]!=retained for a in base.out):continue
  j=vars[0][1];expected=tuple((1,j,*a[2:])if a[0]else a for a in base.out)
  if expected==R.out:return True
 return False
def certify(v,G):
 t=time.perf_counter();C,R=core_extract(G)
 require(all(safe_output(q.out,G.O)for q in G.R),'non-equivariant rule literal')
 require(all(C.balanced([i for k,i in q.src if not k])for q in G.R),'rule imbalance')
 extras=[]
 for q in G.R:
  if q in R:continue
  s=C.symbolic(q.src);z=flatten(q.out,[((1,i,0),)for i in range(sum(k for k,i in q.src))])
  if s is not None and z is not None and s==z:extras.append('composed-full-slices')
  elif ignored_split(C,q):extras.append('erased-side-balance')
  else:raise Refusal('unproved extra rule')
 checked=malformed=0
 for x,y in G.L.items():
  require(C.balanced(x),'literal imbalance')
  z=C.parse(x,canonical=True)
  if z is None:malformed+=1;continue
  require(z.equals(y),'legal literal differs');checked+=1
 return C,R,dict(core_rules=len(R),extra_certificates=extras,legal_literal_exact=checked,balanced_nonlegal_literals=malformed,certification_seconds=time.perf_counter()-t)
def compact(v,G,R):
 return b'NCL1'+wire(v,G.O,{},R,True)[4:]
def read_compact(b):
 require(b[:4]==b'NCL1','wrong contract');v,G=read(b'NGP1'+b[4:]);C,R=core_extract(G)
 require(not G.L and len(R)==len(G.R),'not a core-only checkpoint')
 return v,C
class Dispatch:
 def __init__(self,C,G):self.C=C;self.G=G
 def decode(self,x):
  z=self.C.parse(x)
  return self.G.decode(x) if z is None else z.materialize()

def main():
 p=Path('pcfg_recovered_fit/nominal.ngp');b=p.read_bytes();v,G=read(b)
 C,R,Q=certify(v,G);cp=compact(v,G,R);vv,H=read_compact(cp);assert vv==v
 out=Path('pcfg_legal_compact.ncl');out.write_bytes(cp)
 Q.update(original_sha256=hashlib.sha256(b).hexdigest(),legal_cp_sha256=hashlib.sha256(cp).hexdigest(),legal_cp_bytes=len(cp),legal_cp_raw_plus_tag=len(cp)+1,legal_cp_zlib_plus_tag=len(zlib.compress(cp))+1,legal_cp_lzma_plus_tag=len(lzma.compress(cp))+1)
 # Complete constructed operator-pair control, no official data.
 names=sorted(G.O.mobile);leaves=[(names[0],),(names[1],names[0]),(names[0],names[1],names[0])]
 roots=sorted(set(C.unary)|set(C.binary))
 def call(t,a,b):
  return (t,)+a+((C.binary[t][0],)+b if t in C.binary else ())
 X=[]
 for a in roots:
  for b in roots:
   for c in roots:
    x=call(a,call(b,call(c,leaves[0],leaves[1]),leaves[2]),leaves[1]);X.append(x)
 t=time.perf_counter();Y=[G.decode(x)for x in X];old=time.perf_counter()-t
 t=time.perf_counter();Z=[H.parse(x).materialize()for x in X];new=time.perf_counter()-t
 assert Y==Z and all(y is not None for y in Y)
 Q.update(constructed_operator_triples=len(X),constructed_exact=True,generic_seconds=old,direct_seconds=new,constructed_emitted_symbols=sum(map(len,Y)),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 # Deep duplicating unary chosen by its actual learned full-reference shape.
 doubles=[u for u,q in C.unary.items()if len(q.out)==2 and all(is_full(a)and a[1]==0 for a in q.out)]
 if doubles:
  d=4096;x=(doubles[0],)*d+leaves[2];t=time.perf_counter();z=H.parse(x);assert z.n==len(leaves[2])*(1<<d)
  Q.update(deep_constructed_input=len(x),deep_exact_length_bits=z.n.bit_length(),deep_parse_seconds=time.perf_counter()-t)
 Path('pcfg_legal_compiler_result.json').write_text(json.dumps(Q,indent=2));print(json.dumps(Q))
if __name__=='__main__':main()
