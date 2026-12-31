"""Read another field of a past matching record, not only a prior recency handle. Shared raw source type IDs are learned by the frozen arithmetic grammar, not a manually chosen syntax. All addressing is equality on *actual recorded raw digit spellings*. No inverse calculation or unobserved operand. """
from gsm_arithmetic_deploy import unpackgrammar
from pretrain_value_arithmetic_bridge import ValueLM,collect
from pretrain_value_run_law import DIG,logratio
from pretrain_value_selector import parse,choice
class Records(ValueLM):
 def reset(self):
  super().reset();self.last_original=None;self.exactpair=None;self.held=None;self.recordlog=[]
 def finishnum(self):
  original=bytes(self.num);old=self.last_original;super().finishnum()
  self.exactpair=(old,original) if self.pair is not None else None;self.last_original=original
 def addgap(self,c):
  old=self.pending
  super().addgap(c)
  if old is None and self.pending is not None:
   self.held=None
   if self.prospective is not None and self.exactpair and all(s and all(x in DIG for x in s) for s in self.exactpair):
    self.held=(self.exactpair+(self.prospective,),self.pair[2])
 def observe(self,c):
  last=self.pending is not None and self.at+1==len(self.pending)
  old=self.held if last else None
  if last:self.held=None
  v=super().observe(c)
  if self.ready is not None:self.recordlog.append((self.pos,old))
  return v
class Types:
 def __init__(self,rules):
  # 0=all record types; 1=out-of-vocabulary gap; >=2 indexes unsigned exact raw bytes from shared learned grammar.
  self.val={w:i+2 for i,w in enumerate(sorted({r[0] for r in rules}))}
 def __call__(self,w):return self.val.get(w,1)
class Graph:
 def __init__(self,labels):self.by={};self.labels=labels;self.serial=-1
 def insert(self,rec,rawtype,serial):
  self.serial=serial;tag=self.labels(rawtype)
  for i,x in enumerate(rec):
   r=self.by.setdefault((i,x),{});r[0]=(rec,serial);r[tag]=(rec,serial)
 def lookup(self,anchor,k):
  # Program k excludes bank (raw or verified) and identifies type, input/output ordinal pair, and anchor family. All fields are present on every inserted record.
  a=k%2;k//=2;edge=k%6;tag=k//6;i=edge//2;j=edge%2;j+=j>=i
  if not anchor[a]:return b'',-1
  matches=self.by.get((i,anchor[a]))
  if not matches or tag not in matches:return b'',-1
  rec,t=matches[tag];return rec[j],t
 def offers(self,anchor):
  for a,v in enumerate(anchor):
   if not v:continue
   for i in range(3):
    for tag,(rec,t) in self.by.get((i,v),{}).items():
     for j,w in enumerate(rec):
      if i==j:continue
      ee=i*2+j-(j>i);k=(tag*6+ee)*2+a;yield k,w,t
class History:
 def __init__(self,labels):
  self.graphs=[Graph(labels),Graph(labels)];self.prev=[];self.lexid=-1;self.prodid=-1
 def raw(self,w,gap):
  self.prev.append((w,gap));self.prev=self.prev[-3:];self.lexid+=1
  if len(self.prev)==3:self.graphs[0].insert(tuple(x for x,g in self.prev),self.prev[1][1],self.lexid)
 def producer(self,token):
  self.prodid+=1
  if token is not None:self.graphs[1].insert(token[0],token[1],self.prodid)
def items(docs,model,prev_wire,labels):
 # Offline audit representation equivalent to streaming: use only provenance events at or before this onset, keep sliding raw triples from strictly prior completed runs.
 tree=parse(prev_wire)
 for doc,(rows,L,wb,events) in zip(docs,collect(docs,model)):
  H=History(labels);at=0;idx=0;sr=[];total=L
  assert len(events)==len(model.recordlog)
  for gap,y,closed,lp,h,o in rows:
   at+=len(gap)
   while idx<len(model.recordlog) and model.recordlog[idx][0]<=at:
    H.producer(model.recordlog[idx][1]);idx+=1
   atom,rate=choice(tree,gap,h,o);g=logratio(lp,atom,y,rate,closed);p=lp+g;total+=g
   if p>1e-9:raise ArithmeticError('conditional run mass exceeds 1')
   anc=((h[0] if h else b''),(o[0] if o else b''));active=hit=0
   for bank,G in enumerate(H.graphs):
    for k,w,serial in G.offers(anc):
     code=(k<<1)|bank;active|=1<<code
     if (w==y if closed else w.startswith(y)):hit|=1<<code
   sr.append((gap,p,active,hit))
   at+=len(y)
   if closed:H.raw(y,gap)
  yield sr,total,rows,model.recordlog
