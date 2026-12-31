"""Typed persistent alias normalization for observed raw previous-input/next-line retrieval.
All shapes including write delimiter come from TRAIN witnesses; no evaluator or Python AST.
"""
import re,time,collections
from pretrain_raw_tree_prefix import parse
from pretrain_name_binding import RAWROLE,writeval,readkey,render
class Arena:
 def __init__(self,pairs=RAWROLE):
  self.intern={};self.env={};self.pairs=pairs
 def node(self,item):
  v=self.intern.get(item)
  if v is None:v=len(self.intern)+1;self.intern[item]=v
  return v
 def many(self,kids):
  if len(kids)==1:return kids[0]
  return self.node(('S',tuple(kids)))
 def resolve(self,text,bind):
  if bind and text in self.env:return self.env[text]
  def raw(s):
   kids=[];pos=0
   for m in re.finditer(rb'[A-Za-z_][A-Za-z_0-9]*',s):
    if m.start()>pos:kids.append(self.node(('R',s[pos:m.start()])))
    word=m.group();v=self.env.get(word) if bind else None
    kids.append(v if v is not None else self.node(('I',word)));pos=m.end()
   if pos<len(s):kids.append(self.node(('R',s[pos:])))
   return kids
  def go(forest):
   kids=[]
   for n in forest:
    sub=text[n.start:n.end]
    if bind and sub in self.env:kids.append(self.env[sub]);continue
    if n.kind=='raw':kids.extend(raw(sub));continue
    if n.kind!='closed' or not n.well_nested:kids.append(self.node(('bad',sub)));continue
    kids.append(self.node(('P',n.opener,n.closer,go(n.children))))
   return self.many(kids)
  return go(parse(text,self.pairs))
def trial(R,D,t,base=None):
 from pretrain_name_binding import gain
 cross=collections.Counter();peaks=collections.Counter();n=collections.Counter();ll=collections.defaultdict(list);hd=collections.defaultdict(set);queries={}
 for seq in D:
  worlds=[Arena(),Arena()];history=[{},{}];pending=[None,None];shape_visits=0
  for off,idx in enumerate(seq):
   r=R[idx]
   for j in (0,1):
    # Just observed complete next record. Integrate only complete outcomes, not the final partial line.
    if pending[j] is not None and r.raw.endswith(b'\n'):
     old_key,old_indent=pending[j]
     stored=((None if r.indent==old_indent else r.indent),r.body,r.ending)
     history[j][old_key]=stored
   k=readkey(t,r.body);w=writeval(t,r.body);pred=[None,None]
   for j,world in enumerate(worlds):
    key=None if k is None else world.resolve(k,bool(j));pending[j]=None if key is None else (key,r.indent)
    if key is not None and key in history[j]:
     ind,y,end=history[j][key];pred[j]=(r.indent if ind is None else ind)+y+end
    if w is not None and j==1:
     name,val=w;world.env[name]=world.resolve(val,True)
   if off+1>=len(seq):continue
   nxt=seq[off+1];y=R[nxt].raw
   for j,a in enumerate(pred):
    if a is None:continue
    n[j]+=1;ok=(a==y if y.endswith(b'\n') else a.startswith(y))
    if ok:ll[j].append(base[nxt] if base is not None else -1.);hd[j].add(r.doc)
   if pred[0]!=pred[1]:
    cross['changed']+=1
    if pred[1] is not None and pred[1]==y:cross['genuine_new_topic_hit']+=1
    if pred[0] is not None and pred[0]==y:cross['lost_literal_hit']+=1
   if pred[1] is not None and pred[0] is None:cross['new_support_events']+=1
  for j,w in enumerate(worlds):
   peaks['arena'+str(j)]=max(peaks['arena'+str(j)],len(w.intern));peaks['history'+str(j)]=max(peaks['history'+str(j)],len(history[j]));peaks['binding'+str(j)]=max(peaks['binding'+str(j)],len(w.env))
 out={}
 for j in (0,1):
  a,b=gain(n[j],ll[j]) if base is not None else (None,None)
  out[j]=dict(active=n[j],hits=len(ll[j]),hit_docs=len(hd[j]),full_gain=a,tick=b)
 return dict(methods=out,changed=dict(cross),per_doc_peak=dict(peaks))
def train(ds,score=False):
 from pretrain_name_binding import rows,witnesses,base_lp
 t=time.perf_counter();R,D=rows(ds);E,V,count=witnesses(R,D)
 eligible=[t for t in E if len(V[t])>=2]
 log=base_lp(ds)[0] if score else None
 res=[dict(shape=[x.hex() if x is not None else None for x in t],evidence=trial(R,D,t,log)) for t in eligible]
 return dict(eligible=len(eligible),raw_len=sum(map(len,ds)),results=res,wall_s=time.perf_counter()-t)
