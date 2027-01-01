"""Proper field-law mixture of actual adaptive PPM and adaptive grammar.
All fixed-rate likelihood ratios interval-enclosed, source priority only.
No answer/test access. One shared gate, no field-dependent labels.
"""
import json,base64,sys,time,resource,math
from pathlib import Path
from fractions import Fraction as F
from collections import Counter
from decimal import ROUND_FLOOR,ROUND_CEILING
from raw_typed_grammar import Grammar
from phase167_adaptive_raw_grammar import Adaptive
from phase165_joint_raw_grammar import blob
from raw_lexical_odds import put,get
from big_factor_log_intervals import bounded

def dyadic(m,e):return F(m<<e)if e>=0 else F(m,1<<(-e))
def logv(x):return math.log2(x.numerator)-math.log2(x.denominator)
def score(Q,a,b,fee=0,upper=False):
    R=Counter({2:-fee});v=F(a,b)
    for lo,hi in Q:
        z=1-v+v*(hi if upper else lo);R[z.numerator]+=1;R[z.denominator]-=1
    l,h,_=bounded(R.items(),F(1,128));return h if upper else l

def run(I,G,rows,ppcp):
    t=time.perf_counter();n=len(I);p=4;vals=[]
    for _ in range(6):v,p=get(ppcp,p);vals.append(v)
    assert p==len(ppcp);depth,cap,a0,b0,a1,b1=vals;L=((a0,b0),(a1,b1));M=Adaptive(G);Q=[];prec=(sum(len(a)+len(b)for a,b in I)*128).bit_length();k=0
    for a,b in I:
      for j,w in enumerate((a,b)):
        Z=rows[k];k+=1;assert Z['K']==k-1 and Z['a']==len(w)
        a2,b2=L[j];lr=F((a2+b2)**(len(w)+1),a2*b2**len(w));x=dyadic(Z['lo_m'],Z['lo_e'])*lr;y=dyadic(Z['hi_m'],Z['hi_e'])*lr;A=M.matches(w);lo=M.prob(w,j,prec,ROUND_FLOOR,A);hi=M.prob(w,j,prec,ROUND_CEILING,A);r=(F(lo)*x,F(hi)*y);assert 0<r[0]<=r[1];Q.append(r);M.update(w,j)
    assert k==len(rows);C=Counter();nplus=0
    for l,h in Q:
      if h>1:C[h.numerator]+=1;C[h.denominator]-=1;nplus+=1
    ub=bounded(C.items(),F(1,128))[1];minfee=8*(len(b'JMX1'+blob(ppcp)+blob(M.initial_wire())+put(1)+put(2))-len(ppcp));R=dict(scope='actual TRAIN all-field adaptive input mix; same proper PPM and grammar laws, no answer/test',fields=len(Q),possible_grammar_better=nplus,raw_oracle_upper=float(ub),min_fee_bits=minfee,complete=True,seconds=time.perf_counter()-t)
    if ub<=minfee:R.update(paid_winner=False,all_rates_excluded=True);return R
    # Smooth concave numeric priority. Dyadic/integer candidate rate grid
    # denominator from actual number of fields, not tuned answer metrics.
    Z=[logv((a+b)/2)for a,b in Q];N=len(Z);left=0.;right=1.
    def derivative(p):
      x=0.
      for z in Z:
        if z>=0:
          r=2**(-min(z,1074));x+=(1-r)/(p+(1-p)*r)
        else:
          r=2**max(z,-1074);x+=(r-1)/(1-p+p*r)
      return x
    while (right-left)*N>1:
      m=(left+right)/2
      if derivative(m)>0:left=m
      else:right=m
    cand={1,N-1,max(1,min(N-1,int(left*N))),max(1,min(N-1,int(right*N))),max(1,min(N-1,round((left+right)*N/2)))};out=[];best=None
    for a in sorted(cand):
      b=N;g=math.gcd(a,b);a//=g;b//=g;z=b'JMX1'+blob(ppcp)+blob(M.initial_wire())+put(a)+put(b);fee=8*(len(z)-len(ppcp));l=score(Q,a,b,fee);h=score(Q,a,b,fee,True);q=dict(rate=[a,b],bytes=len(z),paid=[float(l),float(h)]);out.append(q)
      if best is None or l>best[0]:best=(l,z,q)
    R.update(candidates=out,best=best[2],paid_winner=best[0]>0,all_rates_excluded=False,seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if best[0]>0:Path('phase168_field_mix.private.bin').write_bytes(best[1])
    return R
if __name__=='__main__':
 I=tuple((base64.b64decode(r['source'],validate=True),base64.b64decode(r['query'],validate=True))for r in map(json.loads,open(sys.argv[1])));G=Grammar.read(Path(sys.argv[2]).read_bytes());R=run(I,G,list(map(json.loads,open('phase168_ppm_field.private.jsonl'))),Path('phase166_joint_input_ppm.private.bin').read_bytes());Path('phase168_field_mixture.json').write_text(json.dumps(R,indent=2));print(json.dumps(R))
