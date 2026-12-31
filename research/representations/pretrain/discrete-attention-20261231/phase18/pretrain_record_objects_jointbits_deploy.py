"""Joint choice wire → real raw byte predictor, preserving all untargeted pre-existing heads."""
from pretrain_record_objects_compiled import Model as Raw,Writers
from pretrain_record_objects_valuebits_deploy import Model as Coded,Tree,Packed
from pretrain_value_selector import getv
def unpack(w):
 if w[:3]!=b'JP1':raise ValueError('header')
 n,i=getv(w,3);H={}
 for _ in range(n):
  a,i=getv(w,i);b,i=getv(w,i);j=w[i];i+=1
  if (a,b) in H or not j:raise ValueError('row')
  H[a,b]=j
 o=w[i];i+=1;v=[o]
 if o not in (0,1,3,5):raise ValueError('unknown source')
 for z in range((1,2,2,4,4,1)[o]):q,i=getv(w,i);v.append(q)
 return H,tuple(v),Tree(w[i:])
class JointStore(Writers):
 def __init__(self,bg,H,targets,p,tree):
  super().__init__(bg,{k:a for k,a in H.items() if k not in targets});self.p=p;self.tree=tree;self.codetab={};self.bitdata=Packed(tree.bits)
  if p[0]==0:self.depth=max(self.depth,p[1]+1)
 def record(self,r):
  super().record(r)
  if not r:return
  p=self.p;o=p[0];codekey=None;v=None
  if o==1:
   _,s,j=p
   if s in (0,self.bg.typ(r[0])) and j<len(r):codekey=(s,j);v=r[j]
  if o==3:
   _,s,i,j,a=p
   if s in (0,self.bg.typ(r[0])) and max(i,j)<len(r):codekey=(s,i,j,r[i]);v=r[j]
  if codekey is None:return
  ix=self.codetab.get(codekey)
  if ix is None:ix=len(self.codetab);self.codetab[codekey]=ix
  self.bitdata.set(ix,self.tree.encode(v))
 def getleaf(self,r):
  p=self.p;o=p[0]
  if o in (0,5):
   v,_=self.read(p,r);return self.tree.leaves[self.tree.encode(v)] if v is not None else None
  if o==3:
   s,i,j,a=p[1:]
   if a>=len(r):return None
   k=(s,i,j,r[a])
  else:k=p[1:]
  ix=self.codetab.get(k)
  return self.tree.leaves[self.bitdata.get(ix)] if ix is not None else None
class Model(Coded):
 def __init__(self,base,head,wire):
  self.sites,self.program,self.tree=unpack(wire);Raw.__init__(self,base,head)
 def reset(self):
  self.ready=False;Raw.reset(self);self.mem=JointStore(self.bg,self.head,self.sites,self.program,self.tree);self.ready=True;self._new()
 def _new(self):
  self.leaf=None;self.f=0.;self.oprefix=1;self.logb=0.;self.bvec=None;ctx=self.context()
  if not self.ready or ctx not in self.sites:Raw._new(self);return
  self.h0=self.pos[ctx[1]];self.h1=self.tag[ctx];self.n0=self.h0.root;self.n1=self.h1.root;self.atom=None;self.weight=0.;self.alive=False
  self.leaf=self.mem.getleaf(self.row);self.f=self.sites[ctx]/256 if self.leaf is not None else 0.
