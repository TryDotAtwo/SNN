"""All 256 next-prefix masses + exact termination in one pointer-lattice evaluation.
Optional bounded storage of only query-compatible older source occurrences. No reordering by spelling."""
from fractions import Fraction as F
from mention_index import LEX
from mention_pointer import prior,params
class QuerySAM:
 """Process every numeric source spelling only until it is known (in)compatible with a nonempty suffix."""
 def __init__(self,x):
  a=[{}];L=[0];link=[-1];last=0
  for c in x:
   v=len(a);a.append({});L.append(L[last]+1);link.append(0);p=last
   while p>=0 and c not in a[p]:a[p][c]=v;p=link[p]
   if p>=0:
    q=a[p][c]
    if L[p]+1==L[q]:link[v]=q
    else:
     r=len(a);a.append(a[q].copy());L.append(L[p]+1);link.append(link[q])
     while p>=0 and a[p].get(c)==q:a[p][c]=r;p=link[p]
     link[q]=link[v]=r
   last=v
  fin=set()
  while last>0:fin.add(last);last=link[last]
  self.trans=a;self.fin=fin
 def possible(self,raw,a,b):
  t=0
  for i in range(a,b):
   t=self.trans[t].get(raw[i],-1)
   if t<0:return False
   if t in self.fin:return True
  return True

class Project:
 def __init__(self,I,cut,x,buffer_bytes):
  if not x:raise ValueError('empty prefix needs any occurrence, handled by common histogram')
  if not isinstance(buffer_bytes,int) or buffer_bytes<0:raise ValueError('budget')
  self.I,self.cut,self.sam=I,cut,QuerySAM(x);self.wt=max(1,(cut.t.bit_length()+7)//8);self.wn=max(1,(max(0,cut.n-1).bit_length()+7)//8)
  b=self.wn+2*self.wt;self.b=b;self.K=buffer_bytes//b;self.buf=bytearray();self.skip=self.pos=self.packed=0
  if self.K:
   for k,(a,z) in enumerate(I.stream(cut)):
    self.skip=k+1;self.pos=z
    if self.sam.possible(I.raw,a,z):
     self.buf.extend((cut.n-1-k).to_bytes(self.wn,'little')+a.to_bytes(self.wt,'little')+z.to_bytes(self.wt,'little'));self.packed+=1
     if self.packed==self.K:break
  self.visits=self.rescanned=self.iterations=0
 def __call__(self):
  self.iterations+=1;a0=self.wn;w=self.wt
  for i in range(0,len(self.buf),self.b):
   j=int.from_bytes(self.buf[i:i+a0],'little');i+=a0
   a=int.from_bytes(self.buf[i:i+w],'little');z=int.from_bytes(self.buf[i+w:i+2*w],'little')
   self.visits+=1;yield j,a,z
  if self.skip==self.cut.n:return
  for k,m in enumerate(LEX.finditer(self.I.raw,self.pos,self.cut.t),self.skip):
   if k>=self.cut.n:break
   self.rescanned+=1;a,z=m.span()
   if self.sam.possible(self.I.raw,a,z):self.visits+=1;yield self.cut.n-1-k,a,z

def inspect(raw,a,b,d,x,pos):
 # ('stop',byte) means prefix ends inside this source word+separator and next byte is already determined.
 # ('end',None) means boundary exactly; ('go',next position) means prefix extends past the unit.
 l=b-a;n=len(x)-pos;k=min(n,l)
 if memoryview(raw)[a:a+k]!=memoryview(x)[pos:pos+k]:return None,None
 if n<l:return 'stop',raw[a+n]
 k=min(n-l,len(d))
 if memoryview(d)[:k]!=memoryview(x)[pos+l:pos+l+k]:return None,None
 if n<l+len(d):return 'stop',d[n-l]
 if n==l+len(d):return 'end',None
 return 'go',pos+l+len(d)

def next_masses(I,cut,x,shapes,bound,q,g,h,buffer_bytes=0):
 n=cut.n
 if n<=0 or sum(t for s,t in shapes)!=1 or any(t<0 for s,t in shapes):raise ValueError('inactive or unnormalized shape law')
 u,v,z=params(g,h);r=prior(n,q);first=None;P=Project(I,cut,x,buffer_bytes) if x else None
 def firstlaw():
  nonlocal first
  if first is None:
   first={}
   for i,(a,b) in enumerate(I.stream(cut)):
    c=I.raw[a];first[c]=first.get(c,0)+r(n-1-i)
  return first
 def first_of(j):return I.raw[I.select(cut,j,True)[0]]
 def advance(out,alpha,scale):
  c=1 if alpha is None else z*sum(alpha.values())+u*alpha.get(0,0)+v*alpha.get(n-1,0)
  for y,p in firstlaw().items():out[y]+=scale*c*p
  if alpha is None:return
  for j,a in alpha.items():
   if j and u:out[first_of(j-1)]+=scale*u*a
   if j+1<n and v:out[first_of(j+1)]+=scale*v*a
 out=[F(0) for _ in range(256)];stop=F(0)
 if not x:advance(out,None,1)
 else:
  for shape,sw in shapes:
   state={0:None};D=tuple(shape)+(bound,)
   for i,d in enumerate(D):
    nxt={}
    for p,alpha in state.items():
     if p==len(x):advance(out,alpha,sw);continue
     c=1 if alpha is None else z*sum(alpha.values())+u*alpha.get(0,0)+v*alpha.get(n-1,0)
     for j,a,b in P():
      kind,k=inspect(I.raw,a,b,d,x,p)
      if kind is None:continue
      m=c*r(j)+(0 if alpha is None else u*alpha.get(j+1,0)+v*alpha.get(j-1,0))
      if kind=='stop':out[k]+=sw*m
      elif kind=='end' and i+1==len(D):stop+=sw*m
      elif i+1<len(D):
       t=len(x) if kind=='end' else k;row=nxt.setdefault(t,{});row[j]=row.get(j,0)+m
    state=nxt
    if not state:break
 total=stop+sum(out)
 ledger=dict(packed_bytes=len(P.buf) if P else 0,packed_occurrences=P.packed if P else 0,suffix_states=len(P.sam.trans) if P else 0,
             projected_visits=P.visits if P else 0,tail_rescans=P.rescanned if P else 0,frontier_passes=P.iterations if P else 0,first_histogram_built=first is not None)
 return total,stop,out,ledger

def model_vector(model,I,cut,x,buffer_bytes=0):
 """Equivalent to actual source(x), source(x+c) for every byte c, and exact end mass, incl literal/chrono arms."""
 from mention_pointer import demand_context,context
 t=cut.t;tr=model.trigger
 if t<len(tr) or memoryview(I.raw)[t-len(tr):t]!=tr or not cut.n:return None
 if getattr(model,'literal',False):atoms=[(model.constant,F(1))]
 else:
  if hasattr(model,'S'):shapes=model.S;C=demand_context(model.tree,I,cut,model.mode)
  else:shapes=model.shapes;C=context(model.tree,I,cut,0)
  den=2*sum(C.values())+len(shapes);laws=[(sh,F(2*C.get(i,0)+1,den)) for i,sh in enumerate(shapes)]
  if not hasattr(model,'S') and model.mode not in (4,5):return next_masses(I,cut,x,laws,model.bound,*model.k,buffer_bytes=buffer_bytes)
  rev=hasattr(model,'S') or model.mode==4
  atoms=[(I.copy_tail(cut,sh,model.bound,True,rev),w) for sh,w in laws]
 out=[F(0)]*256;end=F(0)
 for b,w in atoms:
  if not b.startswith(x):continue
  if len(b)==len(x):end+=w
  else:out[b[len(x)]]+=w
 return end+sum(out),end,out,dict(deterministic_atoms=len(atoms))
