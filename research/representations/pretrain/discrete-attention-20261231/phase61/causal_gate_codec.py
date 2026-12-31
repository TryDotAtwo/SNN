"""CIG1 shared categorical COPY launch gate dictionary over actual
before-byte context IDs. Fold no overrides back to exact CIC1/CTQ OFF.
Proper base branch always positive; no future-byte lookup in gate.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from math import gcd
from collections import Counter
from ctw_mdl import uv,vi,ul
from ctw_quant_row import row_wire,read_row
from ctw_dict_codec import layout,encode_tail,decode_tail
OFF=3;REF=4;U64=(1<<64)-1

def odds(x):
 a,b=x
 if type(a)!=int or type(b)!=int or a<=0 or b<0:raise ValueError('proper base/copy odds')
 g=gcd(a,b);a//=g;b//=g
 if a+b>U64:raise ValueError('native U64 gate total')
 return a,b
def probability(x):a,b=odds(x);return F(b,a+b)
def gate_wire(g):
 a,b=odds(g)
 if not b:return bytes([OFF])
 mode,p=row_wire((a,b));return bytes([mode])+p
def read_gate(w,i):
 if i>=len(w):raise ValueError('gate')
 m=w[i];i+=1
 if m==OFF:return (1,0),i
 if m not in(0,1,2):raise ValueError('gate mode')
 q,i=read_row(w,i,m);return odds(q),i
def global_wire(base,K,g):
 a,b=odds(g)
 if not b:return base
 if type(K)!=int or K<=0:raise ValueError('copy horizon')
 return b'CIC1'+uv(len(base))+base+uv(K)+uv(a)+uv(b)
def common(base,K,g,dictmode):
 a,b=odds(g)
 if type(K)!=int or K<=0:raise ValueError('copy horizon')
 return b'CIG1'+uv(len(base))+base+uv(K)+uv(a)+uv(b)+bytes([dictmode])
def price(base,K,g,fees,m,active,local):
 if not active:return len(global_wire(base,K,g))
 V=tuple((f,c)for f,c in zip(fees,m)if c);z=len(common(base,K,g,bool(V)))+ul(active)+local
 if V:z+=ul(len(V))+1+sum(f for f,c in V)+layout(tuple(c for f,c in V))[1]
 return z
@dataclass
class Model:
 base:bytes
 K:int
 default:tuple
 entries:tuple
 inline:dict
 refs:dict
 def gate(self,q):return self.entries[self.refs[q]]if q in self.refs else self.inline.get(q,self.default)
 def overrides(self):return {**self.inline,**{q:self.entries[j]for q,j in self.refs.items()}}
 def wire(self):return pack(self.base,self.K,self.default,self.entries,self.inline,self.refs)

def pack(base,K,g,E,I,R):
 g=odds(g);E=tuple(map(odds,E));I={q:odds(v)for q,v in I.items()};R0={}
 if any(type(q)!=int or not 0<=q<1<<32 for q in I.keys()|R.keys())or set(I)&set(R):raise ValueError('context IDs')
 for q,j in R.items():
  if type(j)!=int or not 0<=j<len(E):raise ValueError('reference')
  if E[j]!=g:R0[q]=E[j]
 I={q:v for q,v in I.items()if v!=g};E=tuple(sorted(set(R0.values())));J={q:j for j,q in enumerate(E)};R={q:J[v]for q,v in R0.items()}
 if not I and not R:return global_wire(base,K,g)
 if not g[1] and not any(v[1]for v in I.values())and not any(v[1]for v in E):return base
 out=bytearray(common(base,K,g,bool(E)));seq=tuple(R[q]for q in sorted(R));m=tuple(Counter(seq)[j]for j in range(len(E)))
 if E:
  md,tail=encode_tail(seq,m);out+=uv(len(E))+bytes([md])
  for v in E:out+=gate_wire(v)
 else:tail=b''
 A=sorted(I.keys()|R.keys());out+=uv(len(A));local=0
 for q in A:
  w=uv(q)+(bytes([REF])if q in R else gate_wire(I[q]));out+=w;local+=len(w)
 out+=tail;assert len(out)==price(base,K,g,tuple(len(gate_wire(v))for v in E),m,len(A),local)
 return bytes(out)
def unpack(w,base_hint=None):
 if w[:4]not in(b'CIG1',b'CIC1'):
  if base_hint is not None and w!=base_hint:raise ValueError('base checkpoint')
  if base_hint is None and w[:4]!=b'CTQ1':raise ValueError('base magic')
  return Model(w,0,(1,0),(),{}, {})
 n,i=vi(w,4)
 if i+n>len(w):raise ValueError('embedded base')
 base=w[i:i+n];i+=n
 if base_hint is not None and base!=base_hint:raise ValueError('base checkpoint')
 K,i=vi(w,i);a,i=vi(w,i);b,i=vi(w,i);g=odds((a,b));E=[];I={};R={}
 if w[:4]==b'CIG1':
  if i>=len(w)or w[i]not in(0,1):raise ValueError('dictionary mode')
  md=w[i];i+=1;tailmode=None
  if md:
   D,i=vi(w,i)
   if D<1 or i>=len(w):raise ValueError('dictionary')
   tailmode=w[i];i+=1
   for _ in range(D):q,i=read_gate(w,i);E.append(q)
  n,i=vi(w,i);prev=-1
  for _ in range(n):
   q,i=vi(w,i)
   if not prev<q<1<<32 or i>=len(w):raise ValueError('context order')
   prev=q
   if w[i]==REF:i+=1;R[q]=len(R)
   else:v,i=read_gate(w,i);I[q]=v
  if E:seq,m=decode_tail(w[i:],len(R),len(E),tailmode);R={q:seq[j]for q,j in R.items()}
  elif R or i!=len(w):raise ValueError('tail')
 elif i!=len(w):raise ValueError('global trailing bytes')
 M=Model(base,K,g,tuple(E),I,R)
 if M.wire()!=w:raise ValueError('noncanonical gate checkpoint')
 return M
