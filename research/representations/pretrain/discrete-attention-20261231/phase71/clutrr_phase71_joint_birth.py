"""Joint raw lexical type birth + finite state path emissions, source-only.
No direct-label semantic anchoring assumption; feature and controller born
together. Proper fallback for unobserved type paths and ambiguous mixtures.
"""
from clutrr_phase71_edge import *
from math import log2

def sw(s):return b''.join(put(x)for x in s)
def unsw(w):
 p=0;R=[]
 while p<len(w):x,p=get(w,p);R.append(x)
 return tuple(R)
@dataclass
class Typed:
 base:bytes
 schema:Schema
 A:tuple
 prior:tuple
 F:tuple
 R:dict
 gate:tuple
 def wire(self):
  assert self.F==tuple(sorted(set(self.F)))and all(0<=x<(1<<len(self.F))for s in self.R for x in s)
  z=bytearray(b'LET1'+field(self.base)+field(self.schema.wire())+field(bankwire(self.A))+field(leafwire(self.prior))+field(bankwire(self.F)if self.F else b'')+put(len(self.R)))
  for s,v in sorted(self.R.items()):z+=field(sw(s))+leafwire(v)
  return bytes(z)+put(self.gate[0])+put(self.gate[1])
 @classmethod
 def read(cls,z):
  assert z[:4]==b'LET1';B,p=readfield(z,4);w,p=readfield(z,p);S=Schema.read(w);w,p=readfield(z,p);A=bankread(w);w,p=readfield(z,p);P,k=rowread(w,0,len(A));assert k==len(w);w,p=readfield(z,p);FF=bankread(w)if w else ();n,p=get(z,p);R={}
  for _ in range(n):w,p=readfield(z,p);s=unsw(w);v,p=rowread(z,p,len(A));assert s not in R;R[s]=v
  a,p=get(z,p);b,p=get(z,p);M=cls(B,S,A,P,FF,R,(a,b));assert p==len(z)and M.wire()==z;return M
 def tp(self,e):
  f=ef(e);return sum(1<<i for i,x in enumerate(self.F)if x in f)
 def lawpaths(self,paths):
  C=len(self.A);p=law(self.prior)
  if not paths:return p
  D=[law(self.R.get(tuple(self.tp(e)for e in path),self.prior))for path in paths];return tuple(sum(u[y]for u in D)/len(D)for y in range(C))
 def laws(self,Q):return [self.lawpaths(self.schema.parse(w,q)[0])for w,q in Q]

def build_data(S,R,A):
 I={a:i for i,a in enumerate(A)};E={};F=[];Q=[];P=[0]*len(A);inv=defaultdict(set)
 for i,w,q,y in R:
  j=I[y+b'\n\n'];P[j]+=1;paths,k=S.parse(w,q);V=[]
  for path in paths or ():
   X=[]
   for e in path:
    u=E.get(e)
    if u is None:
     u=len(F);E[e]=u;F.append(ef(e))
     for f in F[-1]:inv[f].add(u)
    X.append(u)
   V.append(tuple(X))
  Q.append((tuple(V),j))
 return F,inv,Q,tuple(P)
def fit_one(base,S,A,P,V,inv,Q,old,end):
 t=perf_counter();C=len(A);prior=law(P);lp=[log2(float(x))for x in prior];single=[(p[0],y)for p,y in Q if len(p)==1];multi=[(p,y)for p,y in Q if len(p)>1];best=None;offers=0;rows=0
 # old features retained; candidates are actual observed lexical tokens.
 F0=old.F;B0=len(Typed(base,S,A,P,(),{},(1,1)).wire());keys=sorted((f for f in inv if f not in F0),key=lambda f:(-len(inv[f]),len(f),f));full=sum(len(inv[f])for f in keys)
 for f in keys:
  if perf_counter()>=end:break
  F1=tuple(sorted(F0+(f,)));mask=[sum(1<<i for i,x in enumerate(F1)if x in v)for v in V];D=defaultdict(lambda:[0]*C)
  for p,y in single:D[tuple(mask[i]for i in p)][y]+=1
  K={};L={};g=0.
  for s,c in D.items():
   c=tuple(c);u=law(c);gain=sum(n*(log2(float(q))-p)for n,q,p in zip(c,u,lp)if n);cost=8*(len(field(sw(s)))+len(leafwire(c)))
   if gain>cost:K[s]=c;L[s]=u;g+=gain
  if not K:offers+=1;continue
  M=Typed(base,S,A,P,F1,K,(1,1));fee=len(M.wire())-B0;v=g-8*fee
  for p,y in multi:
   q=sum(L.get(tuple(mask[i]for i in s),prior)[y]for s in p)/len(p);v+=log2(float(q))-lp[y]
  offers+=1;rows+=len(K)
  if v>0 and (best is None or v>best[0]):best=(v,M,mask)
 if best is None:return None,dict(offers=offers,offered=len(keys),rows=rows,seconds=perf_counter()-t,status='no positive joint proposal')
 v,M,mask=best;L={s:law(c)for s,c in M.R.items()};ratio=F(2)**(-8*(len(M.wire())-B0));W=Counter()
 for p,y in Q:
  if not p:continue
  q=sum(L.get(tuple(mask[i]for i in s),prior)[y]for s in p)/len(p);W[q/prior[y]]+=1
 for a,n in W.items():ratio*=a**n
 if ratio<=1:return None,dict(offers=offers,offered=len(keys),rows=rows,seconds=perf_counter()-t,status='float offer rejected by exact ratio')
 return M,dict(offers=offers,offered=len(keys),rows=rows,seconds=perf_counter()-t,status='exact positive joint',paid_log2_proposal=v,bytes=len(M.wire()),types=1<<len(M.F),states=len(M.R),ratio_numerator_bits=ratio.numerator.bit_length(),ratio_denominator_bits=ratio.denominator.bit_length())
# This offer uses finite-prefix emissions, not a learned all-length semantic
# composition proof. It tests whether simultaneous edge/state birth helps.
if __name__=='__main__':
 t=perf_counter();raw=Path('clutrr_phase68_fit.raw').read_bytes();R=list(records(raw));S=Schema.read(Path('clutrr_phase68_schema.bin').read_bytes());A=tuple(sorted({y+b'\n\n'for i,w,q,y in R}));B=Path('clutrr_phase68_raw_ppm_copy.bin').read_bytes();V,inv,Q,P=build_data(S,R,A);old=Typed(B,S,A,P,(),{},(1,1));M,j=fit_one(B,S,A,P,V,inv,Q,old,t+83.846);print('joint',j,flush=True);J=dict(scope='source joint finite-state lexical-type birth, proper fallback, exact acceptance; no test',records=len(Q),edge_signatures=len(V),features=len(inv),offer=j,baseline_bytes=len(old.wire()),seconds=perf_counter()-t)
 if M is not None:
  z=M.wire();assert Typed.read(z).wire()==z;Path('clutrr_phase71_joint_selected.head').write_bytes(z);ns,n=rawtable(raw,M);Path('clutrr_phase71_joint_selected.nsl').write_bytes(ns);J['matched']=n;J['bytes']=len(z)
 Path('clutrr_phase71_joint_result.json').write_text(json.dumps(J,indent=2));print('complete',J['seconds'],flush=True)
