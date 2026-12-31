"""Exact query-conditioned ordered-occurrence scoring for the learned IVK1 pointer, and lazy IVK2 context.
No dense pairwise transition matrix; duplicate occurrence ranks NEVER silently collapse by value."""
from fractions import Fraction as F
from collections import defaultdict
def prior(n,q):
 if not 1<=q<=256 or n<1:raise ValueError('prior')
 v=F(q,256)
 if v==1:return lambda j:F(1,n)
 Z=(1-v**n)/(1-v)
 return lambda j:v**j/Z
def params(g,h):
 if not 0<=g<=255 or not 0<=h<=255:raise ValueError('tickets')
 u=F(g,256);w=(1-u)*F(h,256);return u,w,1-u-w

def matching(I,cut,target):
 # No hashing or gathering all earlier words; exact raw bytes distinct, including zeroes/dot.
 n=cut.n;raw=I.raw
 for k,(a,b) in enumerate(I.stream(cut)):
  if len(target)==b-a and memoryview(raw)[a:b]==target:yield n-1-k

def typed(I,cut,targets,q,g,h,postings=None):
 n=cut.n
 if not targets:return F(1)
 if n==0:return F(0)
 u,w,z=params(g,h);r=prior(n,q);a=None
 for target in targets:
  c=1 if a is None else z*sum(a.values())+u*a.get(0,0)+w*a.get(n-1,0)
  ranks=matching(I,cut,target) if postings is None else postings(target)
  a={j:(c*r(j)+(0 if a is None else u*a.get(j+1,0)+w*a.get(j-1,0))) for j in ranks}
  if not a:return F(0)
 return sum(a.values())

def predicate(raw,span,delim,fragment,p):
 # returns (stop=0 | advance>0 | mismatch=-1), exact separately typed operand+separator boundaries.
 a,b=span;l=b-a;n=len(fragment)-p;k=min(n,l)
 if memoryview(raw)[a:a+k]!=memoryview(fragment)[p:p+k]:return -1
 if n<=l:return 0
 k=min(n-l,len(delim))
 if memoryview(delim)[:k]!=memoryview(fragment)[p+l:p+l+k]:return -1
 return 0 if n<=l+len(delim) else l+len(delim)
def prefix(I,cut,x,shapes,bound,q,g,h):
 # shapes=(raw separator tuple, proper weight); not assuming a parse, alignment, delimiter exclusion, nor
 # one shared token length. Multiple raw shapes may generate identical or prefix-comparable atoms.
 if not cut.n:raise ValueError('source inactive')
 if sum(sw for shape,sw in shapes)!=1 or any(sw<0 for shape,sw in shapes):raise ValueError('shape mass')
 if not x:return F(1)
 n=cut.n;r=prior(n,q);u,w,z=params(g,h);out=F(0)
 for shape,sw in shapes:
  D=tuple(shape)+(bound,);state={0:None};total=F(0)
  for sl,d in enumerate(D):
   nxt={}
   for p,alpha in state.items():
    c=1 if alpha is None else z*sum(alpha.values())+u*alpha.get(0,0)+w*alpha.get(n-1,0)
    for i,span in enumerate(I.stream(cut)):
     step=predicate(I.raw,span,d,x,p)
     if step<0:continue
     j=n-1-i;v=c*r(j)+(0 if alpha is None else u*alpha.get(j+1,0)+w*alpha.get(j-1,0))
     if step==0:total+=v
     elif sl+1<len(D):
      rows=nxt.setdefault(p+step,{})
      rows[j]=rows.get(j,0)+v
   state=nxt
   if not state:break
  out+=sw*total
 return out

def prev_equal(I,cut,j,span):
 k=-1;v=I.view(span)
 for i,x in enumerate(I.stream(cut)):
  if i>=j:break
  if I.view(x)==v:k=i
 return j-k if k>=0 else 0

def backward_symbols(I,cut,mode):
 p=cut.t;j=cut.n-1
 if mode==0:
  while p:p-=1;yield I.raw[p]
  return
 if mode not in (1,2):raise ValueError('shape abstraction')
 while j>=0:
  sp=I.select(cut,j)
  while p>sp[1]:p-=1;yield I.raw[p]
  yield 256+(prev_equal(I,cut,j,sp) if mode==2 else 0)
  p=sp[0];j-=1
 while p:p-=1;yield I.raw[p]

def context(tree,I,cut,mode):
 if mode<0:return tree[0]
 it=iter(backward_symbols(I,cut,mode));bad=object()
 while tree[1]:
  v=next(it,bad)
  if v not in tree[1]:break
  edge,n=tree[1][v]
  if any(next(it,bad)!=a for a in edge[1:]):break
  tree=n
 return tree[0]

class PostingPlan:
 """Per fixed raw cut and KNOWN teacher target list, optional bounded flat occurrence postings.
 Count pass first. Allocate complete lists or none, largest avoided reread frequency per byte first;
 heuristic only, exact fallback on any miss. Counts/keys/starts/python control cost SEPARATE."""
 def __init__(self,I,cut,targets,post_bytes,weights=None):
  from collections import Counter
  self.I=I;self.cut=cut;self.w=max(1,(max(0,cut.n-1).bit_length()+7)//8)
  if not isinstance(post_bytes,int) or post_bytes<0:raise ValueError('post_bytes')
  # Counter keys come ONLY from supplied operands; don't allocate every old raw spelling on the first pass.
  weight=Counter(targets) if weights is None else dict(weights);self.source={x for x in targets};counts={v:0 for v in self.source}
  lengths={}
  for v in self.source:lengths.setdefault(len(v),[]).append(v)
  def check(a,b):
   k=memoryview(I.raw)[a:b]
   return next((v for v in lengths.get(b-a,()) if k==v),None)
  for sp in I.stream(cut):
   x=check(*sp)
   if x is not None:counts[x]+=1
  self.empty={v for v,j in counts.items() if j==0};self.map={};left=post_bytes
  # Byte feasibility exact, performance ranking heuristic; no needlessly allocating for one-off targets
  # isn't guaranteed globally optimal, but path remains exact for all.
  order=sorted((v for v in counts if counts[v]),key=lambda v:(-F(weight.get(v,0),counts[v]*self.w),v))
  off=0
  for v in order:
   b=counts[v]*self.w
   if b<=left:self.map[v]=(off,off+b);off+=b;left-=b
  self.buf=bytearray(off);head={v:a for v,(a,b) in self.map.items()}
  if head:
   for i,sp in enumerate(I.stream(cut)):
    v=check(*sp)
    if v in head:
     j=head[v];self.buf[j:j+self.w]=(cut.n-1-i).to_bytes(self.w,'little');head[v]+=self.w
 def __call__(self,v):
  if v in self.empty:return
  if v not in self.map:
   yield from matching(self.I,self.cut,v);return
  a,b=self.map[v];w=self.w
  for i in range(a,b,w):yield int.from_bytes(self.buf[i:i+w],'little')

def atom(model,I,cut):
 """Use actual frozen IVL1/IVK1/IVK2 objects loaded by root; no new training, no changing weights."""
 t=cut.t;tr=model.trigger
 if t<len(tr) or memoryview(I.raw)[t-len(tr):t]!=tr or cut.n==0:return None
 if getattr(model,'literal',False):return lambda x:F(model.constant.startswith(x))
 if hasattr(model,'S'):
  C=demand_context(model.tree,I,cut,model.mode);shapes=model.S
 else:
  C=context(model.tree,I,cut,0);shapes=model.shapes
 n=len(shapes);den=2*sum(C.values())+n;ws=[F(2*C.get(j,0)+1,den) for j in range(n)]
 if hasattr(model,'S') or model.mode in (4,5):
  rev=hasattr(model,'S') or model.mode==4
  result=[(I.copy_tail(cut,s,model.bound,True,rev),w) for s,w in zip(shapes,ws)]
  return lambda x:sum((w for s,w in result if s.startswith(x)),F(0))
 return lambda x:prefix(I,cut,x,list(zip(shapes,ws)),model.bound,*model.k)

# Optional consumer-specific exact path: decode only equal-occurrence symbols which the current compressed
# context edge can test. Costs may not beat a full sequential scan; no change to the returned row.
def backward_tokens(I,cut):
 p=cut.t;j=cut.n-1
 while j>=0:
  sp=I.select(cut,j)
  while p>sp[1]:p-=1;yield ('byte',I.raw[p])
  yield ('mention',(j,sp));p=sp[0];j-=1
 while p:p-=1;yield ('byte',I.raw[p])

def needed_label(I,cut,kind,arg,allowed,mode):
 if kind=='byte':return arg if arg in allowed else None
 if mode==1:return 256 if 256 in allowed else None
 j,span=arg;req={v-256 for v in allowed if isinstance(v,int) and v>=256}
 if not req:return None
 target=I.view(span);older=sorted(d for d in req if 0<d<=j);eq=[]
 # Cheap direct probes first when their conservative raw-account bound permits. Otherwise do one pass.
 if older and len(older)*(I.g if I.K else cut.t)>cut.t:
  d=prev_equal(I,cut,j,span);return 256+d if d in req else None
 for d in older:
  v=I.select(cut,j-d)
  if I.view(v)==target:eq=(d,v);break
 if eq:
  d,v=eq
  # Any earlier match than this smallest matching allowed lag must have unaccepted smaller lag.
  from mention_index import LEX
  for m in LEX.finditer(I.raw,v[1],span[0]):
   if I.view(m.span())==target:return None
  return 256+d
 if 0 not in req:return None
 for i,v in enumerate(I.stream(cut)):
  if i>=j:break
  if I.view(v)==target:return None
 return 256

def demand_context(tree,I,cut,mode):
 if mode<=0:return context(tree,I,cut,mode)
 it=iter(backward_tokens(I,cut))
 while tree[1]:
  a=next(it,None)
  if a is None:break
  key=needed_label(I,cut,*a,tree[1],mode)
  if key not in tree[1]:break
  edge,n=tree[1][key]
  for x in edge[1:]:
   a=next(it,None)
   if a is None or needed_label(I,cut,*a,{x},mode)!=x:return tree[0]
  tree=n
 return tree[0]
