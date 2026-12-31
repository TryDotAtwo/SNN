"""Portable learned stable segmented reorder adapter over causal raw fields."""
import gzip,hashlib
import pretrain_native_shared_normalizer_deploy_20261231 as D
import pretrain_native_learned_reorder_compiled_20261231 as W
import pretrain_native_learned_reorder_literals_20261231 as P
def wrap(base,sorters):
 if not sorters:return base
 roots=[];ids={};P={}
 for j,r in sorted(sorters.items()):
  w=r.wire()
  if w not in ids:ids[w]=len(roots);roots.append(w)
  P[j]=ids[w]
 x=b'SOW1'+D.field(base)+D.uv(len(roots))+b''.join(D.field(w) for w in roots)+D.uv(len(P))+b''.join(bytes([j])+D.uv(k) for j,k in P.items())
 z=b'SZ1'+gzip.compress(x,mtime=0)
 return min((x,z),key=lambda x:(len(x),x))
def pack(maps,P,sorters):
 base,info=D.pack(maps,P);w=wrap(base,sorters)
 return w,dict(base_bytes=len(base),wire_bytes=len(w),sorter_roots=len({m.wire() for m in sorters.values()}),sorter_roles=sorted(sorters),base_codec=info)
class Model(D.Model):
 def __init__(self,w):
  self.sorters={};self.full_wire=w
  x=gzip.decompress(w[3:]) if w.startswith(b'SZ1') else w
  if x.startswith(b'SOW1'):
   r=D.Reader(x);r.get(4);base=r.field();R=[P.load(r.field()) for _ in range(r.u())]
   for _ in range(r.u()):
    j=r.get(1)[0];k=r.u()
    if j in self.sorters or k>=len(R):raise ValueError('sorter root')
    self.sorters[j]=R[k]
   if r.i!=len(r.w):raise ValueError('trailing')
   super().__init__(base)
   for j in self.sorters:
    p=self.P.get(j)
    if p is None or p.kind!=1 or p.adapter>=0:raise ValueError('sorter provider')
   self.wrapper_decoded_bytes=len(x)
  else:super().__init__(w);self.wrapper_decoded_bytes=0
 def mode(self,raw):
  j=len(raw);R=self.sorters.get(j)
  if R is None:return super().mode(raw)
  p=self.P[j];X=tuple(raw[p.source].split())
  Y,used=D.expand(X,self.M[p.map]) if p.map>=0 else (X,False)
  Z=R(Y);used|=Z!=Y
  if any(not z or any(a in b' \t\r\n\f\v;' for a in z) for z in Z):return None
  y=p.pre+p.sep.join(Z)+p.post
  if not used:
   if p.mode==1:return None
   if p.mode==2:
    if p.fallback<0:return None
    y=raw[p.fallback]
  if b';' in y or b'\r' in y or b'\n' in y:return None
  return y,p.gate
