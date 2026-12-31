"""RBP1/RBD1: raw substring predicate block, sparse signature readout,
proper inline/shared categorical row representation. RAL1 prior is OFF.
Actual input ABI is two ordered byte strings, never base64 text/labels.
"""
from fractions import Fraction as F
from collections import Counter,defaultdict
from dataclasses import dataclass
from bcd_codec import row_wire,read_row,proper,price,encode_tail,decode_tail,ul,uv,vi,nbytes,REF
from raw_lexical_odds import pack as ral_pack,unpack as ral_unpack


def feature_wire(f):
 ch,w=f
 if ch not in (0,1)or type(w)!=bytes or not w:raise ValueError('nonempty raw substring predicate')
 return bytes([ch])+uv(len(w))+w

def header(S,P,features,magic):
 if len(S)<2 or tuple(S)!=tuple(sorted(set(S)))or len(S)!=len(P)or any(type(x)!=int or x<=0 for x in P)or any(type(x)!=bytes for x in S):raise ValueError('categorical labels/prior')
 return magic+uv(len(S))+b''.join(uv(len(x))+x+uv(n)for x,n in zip(S,P))+uv(len(features))+b''.join(feature_wire(f)for f in features)

def off(S,P):
 header(tuple(S),tuple(P),(),b'RBP1');return ral_pack(S,P,{})
def base(P):return tuple(F(x,sum(P))for x in P)
def key_bytes(K):return nbytes(K)
@dataclass
class Model:
 labels:tuple
 prior:tuple
 features:tuple
 inline:dict
 entries:tuple
 refs:dict
 def law(self,sig):return self.entries[self.refs[sig]]if sig in self.refs else self.inline.get(sig,base(self.prior))
 def signature(self,channels):
  if len(channels)!=2 or any(type(x)!=bytes for x in channels):raise ValueError('two raw byte channels')
  return sum(int(w in channels[ch])<<i for i,(ch,w)in enumerate(self.features))
 def predict(self,channels):return self.law(self.signature(channels))
 def wire(self):return pack(self.labels,self.prior,self.features,self.inline,self.entries,self.refs)

def pack(S,P,Fm,I,E,R):
 S=tuple(S);P=tuple(P);Fm=tuple(Fm);C=len(S);B=base(P);K=len(Fm)
 if Fm!=tuple(sorted(set(Fm)))or set(I)&set(R)or any(type(s)!=int or not 0<=s<1<<K for s in I.keys()|R.keys()):raise ValueError('canonical features/signatures')
 V={s:proper(q,C)for s,q in I.items()};V={s:q for s,q in V.items()if q!=B};W={}
 for s,j in R.items():
  if type(j)!=int or not 0<=j<len(E):raise ValueError('row ref')
  q=proper(E[j],C)
  if q!=B:W[s]=q
 if not V and not W:return off(S,P)
 if not K:raise ValueError('active signature requires predicates')
 E=tuple(sorted(set(W.values())));J={q:i for i,q in enumerate(E)};R={s:J[q]for s,q in W.items()};ids=sorted(V.keys()|R.keys());rseq=tuple(R[s]for s in ids if s in R);m=tuple(Counter(rseq)[j]for j in range(len(E)))
 out=bytearray(header(S,P,Fm,b'RBD1'if E else b'RBP1'));H=len(out)
 if E:
  mode,tail=encode_tail(rseq,m);out+=uv(len(E))+bytes([mode])
  for q in E:out+=row_wire(B,q)
 else:tail=b''
 out+=uv(len(ids));local=0;k=key_bytes(K)
 for s in ids:
  w=s.to_bytes(k,'little')+(bytes([REF])if s in R else row_wire(B,V[s]));out+=w;local+=len(w)
 out+=tail;assert len(out)==price(H,tuple(len(row_wire(B,q))for q in E),m,len(ids),local)
 return bytes(out)

def unpack(w):
 if w[:4]==b'RAL1':
  S,P,W=ral_unpack(w);off(S,P)
  if W:raise ValueError('only common prior RAL1')
  return Model(tuple(S),tuple(P),(),{},(),{})
 if w[:4]not in (b'RBP1',b'RBD1'):raise ValueError('magic')
 C,i=vi(w,4);S=[];P=[]
 for _ in range(C):
  n,i=vi(w,i)
  if i+n>len(w):raise ValueError('label')
  S.append(w[i:i+n]);i+=n;n,i=vi(w,i);P.append(n)
 K,i=vi(w,i);Fm=[]
 for _ in range(K):
  if i>=len(w):raise ValueError('predicate')
  ch=w[i];i+=1;n,i=vi(w,i)
  if i+n>len(w):raise ValueError('pattern')
  Fm.append((ch,w[i:i+n]));i+=n
 S=tuple(S);P=tuple(P);Fm=tuple(Fm);B=base(P);E=[];mode=None
 if w[:4]==b'RBD1':
  D,i=vi(w,i)
  if D<1 or i>=len(w):raise ValueError('dictionary')
  mode=w[i];i+=1
  for _ in range(D):q,i=read_row(w,i,B);E.append(q)
 n,i=vi(w,i);k=key_bytes(K);I={};R={};prev=-1
 for _ in range(n):
  if i+k>=len(w):raise ValueError('signature')
  s=int.from_bytes(w[i:i+k],'little');i+=k
  if not prev<s<1<<K:raise ValueError('signature order')
  prev=s
  if w[i]==REF:
   i+=1;R[s]=len(R)
  else:q,i=read_row(w,i,B);I[s]=q
 if E:
  seq,m=decode_tail(w[i:],len(R),len(E),mode);R={s:seq[j]for s,j in R.items()}
 elif R or i!=len(w):raise ValueError('tail')
 M=Model(S,P,Fm,I,tuple(E),R)
 if M.wire()!=w:raise ValueError('noncanonical')
 return M

def score(M,docs,Y):
 if len(docs)!=len(Y):raise ValueError('observations')
 A=Counter({2:-8*len(M.wire())})
 for x,y in zip(docs,Y):
  q=M.predict(x)[y];A[q.numerator]+=1;A[q.denominator]-=1
 return A
