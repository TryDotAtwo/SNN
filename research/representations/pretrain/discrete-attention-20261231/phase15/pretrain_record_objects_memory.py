"""One table serves both adaptive latest and stable modal output for a learned source type/key role/read role. No sport tokens. All writes at completed record; queries at field starts see only earlier fields. Explicit current-field copy and arbitrary backward rank strengthen lexical comparator."""
from collections import defaultdict
from pretrain_record_objects_base import Hist
class Cell(Hist):
 def add(self,x,serial):
  if not hasattr(self,'seen'):self.seen={}
  self.last=x;self.seen[x]=serial;self.increment(x)
class Memory:
 def __init__(self,bg):
  self.bg=bg;self.simple=defaultdict(lambda:defaultdict(Cell));self.idx=defaultdict(lambda:defaultdict(lambda:defaultdict(Cell)))
  self.history=[];self.offsets=defaultdict(list);self.serial=0
 def field(self,w):self.offsets[w].append(len(self.history));self.history.append(w)
 def record(self,row):
  if not row:return
  tags=(0,self.bg.typ(row[0]));self.serial+=1
  for tag in tags:
   sim=self.simple[tag]
   for j,w in enumerate(row):v=sim[j];v.add(w,self.serial);v.tick=self.serial
   for i,k in enumerate(row):
    obj=self.idx[k][tag,i]
    for j,w in enumerate(row):
     if j==i:continue # current-anchor copy is a lexical control action for all anchors
     v=obj[j];v.add(w,self.serial);v.tick=self.serial
 def candidates(self,prefix):
  for a,w in enumerate(prefix):yield (5,a),w,None
  for tg,cs in self.simple.items():
   for j,c in cs.items():yield (1,tg,j),c.last,c.tick;yield (2,tg,j),c.mode,c.tick
  for a,v in enumerate(prefix):
   for (tg,i),cells in self.idx.get(v,{}).items():
    for j,c in cells.items():
     yield (3,tg,i,j,a),c.last,c.tick
     yield (4,tg,i,j,a),c.mode,c.tick
 def read(self,p,prefix,control=False):
  if p is None:return None,None
  o,*z=p
  if o==0:return (self.history[-1-z[0]],None) if z[0]<len(self.history) else (None,None)
  if o==5:return (prefix[z[0]],None) if z[0]<len(prefix) else (None,None)
  if o<=2:
   tag,j=z;c=self.simple.get(tag,{}).get(j)
  else:
   tag,i,j,a=z
   if a>=len(prefix):return None,None
   c=self.idx.get(prefix[a],{}).get((tag,i),{}).get(j)
   if c is not None and control:c=self.simple.get(tag,{}).get(j)
  if c is None:return None,None
  w=c.last if o in (1,3) else c.mode
  return w,c.seen[w]
