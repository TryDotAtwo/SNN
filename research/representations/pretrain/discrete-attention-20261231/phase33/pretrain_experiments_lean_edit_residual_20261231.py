"""Add one paid optional proper whole-event edit expert to strong frozen retrieval, FIT only."""
import edit_fit as E
import numpy as np, time, collections, math, json, struct
from fractions import Fraction as F
from pathlib import Path
R=E.ROOT
def retrieval_ratios(data,wire):
 assert wire[:4]==b'RLP1';a,b=map(int,wire[4:6]);n=struct.unpack_from('<I',wire,6)[0];lit=wire[10:];assert len(lit)==n
 g=F(a,256);h=F(b,256);out=[]
 for i,(d,m) in enumerate(zip(data.D,data.slen)):
  m=int(m);y=d[m+1:];p=int(data.off[i])+m+1
  A=[1-g+g*F(u*(1<<64),v*int(k))for(u,v),k in zip(E.source_lookup(d[:m],y),data.bn[p:p+len(y)])]
  s=F(math.prod(q.numerator for q in A),math.prod(q.denominator for q in A))
  z=(1-h)*s
  if y==lit:z+=h/data.B[i]
  out.append(z)
 return out
def mixwire(data,rp,ep,h):
 if not h:return E.full(data.base,rp)
 return E.full(data.base,b'EMP1'+bytes([h])+struct.pack('<HH',len(rp),len(ep))+rp+ep)
def test(data,rp,ratios,model,label):
 st=time.perf_counter();m=json.loads((R/(model+'.json')).read_text());m['overrides']={int(k):v for k,v in m['overrides'].items()};Z=data.bounds(m);m['gate']=255;ep=E.wire(m) # explicit active operator payload; inner gate ignored in EMP1.
 g=E.bestgate((E.logs(Z[0])+E.logs(Z[1]))/2 - data.logB - np.array([math.log(u.numerator)-math.log(u.denominator)for u in ratios]))
 def score(h):
  w=F(h,256);cp=mixwire(data,rp,ep,h);out=[];raw=[]
  for M,K in Z:
   q=E.copy_score(data.rawscore)
   for a,b,r,B in zip(M,K,ratios,data.B):E.factor(q,(1-w)*r+w*E.fracscale(a,b)/B)
   raw.append(q);out.append(E.priced(q,len(cp)))
  return tuple(out),tuple(raw),cp
 old,_,_=score(0);new,raw,cp=score(g);sign=E.csign(new,old)
 if sign>0:
  (R/(label+'.bin')).write_bytes(cp)
 print(json.dumps(dict(kind='EDIT_RESIDUAL',model=model,gate=g,sign=sign,wire=len(cp),old_paid=old[0].bits(),new_paid=new[0].bits(),raw=raw[0].bits(),wall=time.perf_counter()-st,sha=E.sha(cp))),flush=True)
 return sign
if __name__=='__main__':
 import sys
 st=time.perf_counter();data=E.Data((R/'shared_base/base.bin').read_bytes());rp=(R/'retrieval.bin').read_bytes()[12+len(data.base):];assert E.full(data.base,rp)==(R/'retrieval.bin').read_bytes()
 ratios=retrieval_ratios(data,rp)
 print(json.dumps(dict(kind='PREP',wall=time.perf_counter()-st)),flush=True)
 for model in sys.argv[1:]:test(data,rp,ratios,model,'mix_'+model)

