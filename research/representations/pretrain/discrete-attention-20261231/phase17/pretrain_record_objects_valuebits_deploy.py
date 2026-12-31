"""Portable raw byte predictor with learned prefix-code states stored in physical b-bit payloads.
External base, keys→slot dictionary, strings, other heads and transient pending input cost separately.
"""
import math
from pretrain_record_objects_compiled import Model as Raw,Writers
from pretrain_record_objects_valuebits import path
from pretrain_value_selector import getv
class Tree:
 def __init__(self,w):
  if w[:3]!=b'VB1':raise ValueError('format')
  n,o=getv(w,3);body=w[o:]
  if not n or len(body)!=(n+7)//8 or (n%8 and body[-1]&((1<<(8-n%8))-1)):raise ValueError('size/padding')
  stack=[1];leaves=[];self.split=set()
  for i in range(n):
   if not stack:raise ValueError('extra node')
   v=stack.pop()
   if body[i//8]>>(7-i%8)&1:self.split.add(v);stack.extend((2*v+1,2*v))
   else:leaves.append(v)
  if stack:raise ValueError('missing nodes')
  self.leaves=leaves;self.ids={v:i for i,v in enumerate(leaves)};self.bits=(len(leaves)-1).bit_length()
 def encode(self,w):
  for node in path(w):
   i=self.ids.get(node)
   if i is not None:return i
  raise ValueError('malformed tree splits past END')
class Packed:
 def __init__(self,b):self.b=b;self.data=bytearray()
 def set(self,i,v):
  b=self.b
  if v<0 or v>=(1<<b):raise ValueError('code')
  if b==0:return
  p=i*b;stop=(p+b+7)//8
  if len(self.data)<stop:self.data.extend(bytes(stop-len(self.data)))
  start=p//8;shift=p%8;a=int.from_bytes(self.data[start:stop],'little');mask=((1<<b)-1)<<shift
  self.data[start:stop]=((a&~mask)|(v<<shift)).to_bytes(stop-start,'little')
 def get(self,i):
  p=i*self.b;return (int.from_bytes(self.data[p//8:(p+self.b+7)//8],'little')>>(p%8))&((1<<self.b)-1) if self.b else 0
class Store(Writers):
 def __init__(self,bg,H,tree):
  if any(p[0]==4 for p,j in H.values()):raise ValueError('only latest-keyed states')
  super().__init__(bg,{ctx:x for ctx,x in H.items() if x[0][0]!=3});self.tree=tree;self.proj=sorted({p[1:4] for p,j in H.values() if p[0]==3});self.address={};self.coded=Packed(tree.bits)
 def record(self,r):
  super().record(r)
  if not r:return
  typ=self.bg.typ(r[0])
  for s,i,j in self.proj:
   if s not in (0,typ) or max(i,j)>=len(r):continue
   key=s,i,j,r[i];slot=self.address.get(key)
   if slot is None:slot=len(self.address);self.address[key]=slot
   self.coded.set(slot,self.tree.encode(r[j]))
 def code(self,p,pre):
  s,i,j,a=p[1:]
  if a>=len(pre):return None
  slot=self.address.get((s,i,j,pre[a]))
  return self.tree.leaves[self.coded.get(slot)] if slot is not None else None
class Model(Raw):
 def __init__(self,base,head,wire):self.tree=Tree(wire);super().__init__(base,head)
 def reset(self):
  self.ready=False;super().reset();self.mem=Store(self.bg,self.head,self.tree);self.ready=True;self._new()
 def _new(self):
  self.leaf=None;self.f=0.;self.oprefix=1;self.logb=0.;self.bvec=None
  if not getattr(self,'ready',False):super()._new();return
  ctx=self.context();p,j=self.head.get(ctx,(None,0))
  if p is None or p[0]!=3:super()._new();return
  self.h0=self.pos[ctx[1]];self.h1=self.tag[ctx];self.n0=self.h0.root;self.n1=self.h1.root;self.atom=None;self.weight=0.;self.alive=False
  self.leaf=self.mem.code(p,self.row);self.f=j/256 if self.leaf is not None else 0.
 def _v(self):
  if self.cache is not None:return self.cache
  wb,d,B=super()._v();self.bvec=B;c=self.leaf;u=self.oprefix
  if c is None:return self.cache
  gap=c.bit_length()-u.bit_length()
  if gap<=0 or c>>gap!=u:return self.cache # class already satisfied or impossible
  # E(u) strictly contains this leaf. P_native(E(u))=1; posterior via exact class ratio.
  h=math.log1p(-self.f)+self.logb-math.log(self.f)
  if h<=0:
   s=math.exp(h);a=s/(1+s);v=1/(1+s)
  else:
   s=math.exp(-h);a=1/(1+s);v=s/(1+s)
  if (c>>(gap-1))&1:
   k=min(8,gap-1);val=(c>>(gap-k-1))&((1<<k)-1);lo=val<<(8-k);ix=[x for x in range(lo,lo+(1<<(8-k))) if x not in self.bg.S]
  else:ix=list(self.bg.S)
  den=math.fsum(B[x] for x in ix)
  if not den:raise ArithmeticError('impossible class or numeric underflow')
  out=[a*p for p in B]
  for x in ix:out[x]+=v*B[x]/den
  self.cache=wb,d,out;return self.cache
 def observe(self,x):
  self._v();b=self.bvec[x];old_u=self.oprefix;old_l=self.logb;r=super().observe(x)
  if x not in self.bg.S:self.oprefix=((old_u*2+1)<<8)|x;self.logb=old_l+math.log(b)
  return r
