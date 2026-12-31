"""Proper one-bit field memory with no lookahead on an arbitrary positive causal byte
backbone: store membership of the first native symbol in a learned arbitrary set.
The empty field has the END symbol, merging the two raw stopping bytes. All
return values routed to the same class have the same stored bit. All selection
below is fitted on previous records, not the held-out Retrosheet season.
"""
import numpy as np,math
from collections import defaultdict
from pretrain_record_objects_base import Hist
from pretrain_record_objects_compiled import Writers
from pretrain_record_objects_fit import unpack
from pretrain_value_selector import LN2,vi
def observations(docs,bg,head):
 H=unpack(head);S=[];T=[];V=[];W=[];F=[];ID=[];full=[];prev=[];ws=[];wraw=[];walt=[]
 for di,doc in enumerate(docs):
  rows=[None];
  h0=defaultdict(Hist);h1=defaultdict(Hist);odds=0.;t=0;M=Writers(bg,H,True,True);fl0=defaultdict(lambda:np.zeros(257));fl1=defaultdict(lambda:np.zeros(257))
  for ctx,pre,y,close,lp,marker in bg.events(doc):
   p,j=H.get(ctx,(None,0));v,tick=M.read(p,pre);a=h0[ctx[1]];b=h1[ctx];tok=y[0] if y else 256
   if p is not None and p[0]==3 and v is not None and (close or y):
    alt,t0=M.read(p,pre,True);assert alt is not None;full.append(v);prev.append(alt);wraw.append(rows[tick]);walt.append(rows[t0]);ws.append((di,tick,tuple(p[1:4]),pre[p[-1]]))
    c=doc[max(0,t-bg.wb.order):t];pr=np.r_[bg.wb.vector(c),0.];pr[256]=pr[list(bg.S)].sum();pr[list(bg.S)]=0
    z=(1/(1+math.exp(-odds))) if odds>=0 else math.exp(odds)/(1+math.exp(odds));ua=len(a.r);ub=len(b.r);e0=ua/(a.total+ua) if a.total else 1.;e1=ub/(b.total+ub) if b.total else 1.
    P=pr*((1-z)+z*e0*e1)
    if a.total:P+=z*e1/(a.total+ua)*fl0[ctx[1]]
    if b.total:P+=z/(b.total+ub)*fl1[ctx]
    assert abs(P.sum()-1)<1e-11
    S.append(P);V.append(v[0] if v else 256);W.append(alt[0] if alt else 256);T.append(tok);F.append(j/256);ID.append(di)
   if close:
    l=0.
    for i in range(t,t+len(y)):raw,_=bg.pr(doc,i);l+=math.log(raw)
    l+=math.log(bg.pr(doc,t+len(y))[1]);odds+=b.logmass(y,True,a.logmass(y,True,l))-l;a.increment(y);b.increment(y);fl0[ctx[1]][tok]+=1;fl1[ctx][tok]+=1
    M.field(y)
    if marker==10:
     row=pre+(y,);M.record(row);rows.append(bytes([bg.sep]).join(row)+b"\n")
    t+=len(y)+1
   else:t+=len(y)
 return np.asarray(S),np.array(V),np.array(W),np.array(T),np.array(F),np.array(ID),full,prev,ws,wraw,walt
