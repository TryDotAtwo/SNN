"""Proper grammar whose raw reserve is the SAME causal byte PPM law.
All latent paths producing the same public raw prefix share old state.
DP in likelihood-ratio coordinates: raw continuation cancels old byte
law, forced literal/capture/delimiter edges pay exact inverse old mass.
No old replay per latent path; all ambiguity retained, post-field update.
"""
from pathlib import Path
from decimal import Decimal as D,localcontext,ROUND_FLOOR,ROUND_CEILING
from fractions import Fraction as F
from collections import Counter
from math import gcd,log2
import json,base64,struct,sys,time,resource
from raw_typed_grammar import Grammar
from phase167_adaptive_raw_grammar import Adaptive
from phase165_joint_raw_grammar import blob
from phase168_field_mixture import score,logv
from raw_lexical_odds import put,get
from big_factor_log_intervals import bounded

def prefix_inv(rows,prec,lower):
    with localcontext() as c:
        c.prec=prec;c.rounding=ROUND_FLOOR if lower else ROUND_CEILING;c.Emin=-999999999;c.Emax=999999999;A=[D(1)]
        for v in rows:
            m,e=(v[0],v[1])if lower else(v[2],v[3]);z=D(m<<e)if e>=0 else D(m)/D(1<<(-e));A.append(A[-1]*z)
        return A

def ratio(M,w,j,A,PL,PU,prec,lower):
    n=len(w)
    with localcontext() as c:
      c.prec=prec;c.rounding=ROUND_FLOOR if lower else ROUND_CEILING;c.Emin=-999999999;c.Emax=999999999;z=D(0);one=D(1);half=one/2;rr=D(M.reserve)/D(M.total);atomw={r:D(r)/D(M.total)for _,r in M.atoms}
      def inv(p,q):
        if p==q:return one
        return PL[q]/PU[p]if lower else PU[q]/PL[p]
      t,d=M.rows[j];T=[D(v)/D(sum(t))for v in t];K=[D(v)/D(sum(d))for v in d];DW=tuple(M.G.tok.words[k]for k in (M.G.source_delims if j==0 else M.G.query_delims));B=[z]*(n+1);B[0]=one;S=[]
      for q in M.G.templates:
        op=[]
        for i,a in enumerate(q.anchors):
          if i:op.append(None)
          op.append(a)
        S.append((op,[[z]*(n+1)for _ in range(len(op)+1)],[z]*len(op)))
      final=z
      for i in range(n+1):
        v=z
        for k,(ops,V,C) in enumerate(S):
          V[0][i]+=B[i]*T[k]
          for h,a in enumerate(ops):
            x=V[h][i]
            if a is not None:
              if x and w.startswith(a,i):q=i+len(a);V[h+1][q]+=x*inv(i,q)
            else:
              C[h]=C[h]*half+x*rr;V[h+1][i]+=C[h]*half
              if x:
                for q,r in A[i]:V[h+1][q]+=x*atomw[r]*inv(i,q)
          v+=V[-1][i]
        if i==n:final=v*K[0]
        elif v:
          for k,a in enumerate(DW):
            if w.startswith(a,i):q=i+len(a);B[q]+=v*K[k+1]*inv(i,q)
      if not final.is_finite()or final<=0:raise ArithmeticError('positive ratio interval unresolved')
      return final

def fit_gate(Q,ppcp,gcp):
    N=len(Q);C=Counter();nplus=0
    for l,h in Q:
      if h>1:C[h.numerator]+=1;C[h.denominator]-=1;nplus+=1
    ub=bounded(C.items(),F(1,128))[1];out=[];best=None
    Z=[logv((a+b)/2)for a,b in Q];left=0.;right=1.
    def der(p):
      x=0.
      for z in Z:
        if z>=0:r=2**(-min(z,1074));x+=(1-r)/(p+(1-p)*r)
        else:r=2**max(z,-1074);x+=(r-1)/(1-p+p*r)
      return x
    while (right-left)*N>1:
      m=(left+right)/2
      if der(m)>0:left=m
      else:right=m
    cand={1,N-1,N,max(1,min(N-1,int(left*N))),max(1,min(N-1,int(right*N))),max(1,min(N-1,round((left+right)*N/2)))}
    for a in sorted(cand):
      b=N;g=gcd(a,b);a//=g;b//=g;z=b'JMR1'+blob(ppcp)+blob(gcp)+put(a)+put(b);fee=8*(len(z)-len(ppcp));l=score(Q,a,b,fee);h=score(Q,a,b,fee,True);q=dict(rate=[a,b],bytes=len(z),paid=[float(l),float(h)]);out.append(q)
      if best is None or l>best[0]:best=(l,z,q)
    return dict(fields=N,possible_better=nplus,oracle_upper=float(ub),candidates=out,best=best[2],paid_winner=best[0]>0),best[1]if best[0]>0 else ppcp

def run(I,G,ppcp,ledger):
    t=time.perf_counter();N=sum(len(a)+len(b)for a,b in I);assert ledger[:4]==b'PBI1'and struct.unpack_from('<Q',ledger,4)[0]==N and len(ledger)==12+32*N
    p=4;V=[]
    for _ in range(6):v,p=get(ppcp,p);V.append(v)
    assert p==len(ppcp);L=((V[2],V[3]),(V[4],V[5]));M=Adaptive(G);prec=(N*128).bit_length();Q=[];pos=12
    for a,b in I:
      for j,w in enumerate((a,b)):
        rows=tuple(struct.iter_unpack('<QqQq',ledger[pos:pos+32*len(w)]));pos+=32*len(w);PL=prefix_inv(rows,prec,True);PU=prefix_inv(rows,prec,False);A=M.matches(w);l=ratio(M,w,j,A,PL,PU,prec,True);h=ratio(M,w,j,A,PL,PU,prec,False);a2,b2=L[j];r=F((a2+b2)**(len(w)+1),a2*b2**len(w));q=(F(l)*r,F(h)*r);assert q[0]<=q[1];Q.append(q);M.update(w,j)
    assert pos==len(ledger);R,z=fit_gate(Q,ppcp,M.initial_wire());R.update(scope='TRAIN proper adaptive grammar with same PPM byte reserve and exact all-path ratio, no answer/test',seconds=time.perf_counter()-t,precision=prec,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);return R,z
if __name__=='__main__':
 I=tuple((base64.b64decode(r['source'],validate=True),base64.b64decode(r['query'],validate=True))for r in map(json.loads,open(sys.argv[1])));G=Grammar.read(Path(sys.argv[2]).read_bytes());R,z=run(I,G,Path('phase166_joint_input_ppm.private.bin').read_bytes(),Path('phase170_ppm_byte.private.bin').read_bytes());Path('phase170_ppm_reserve_grammar.json').write_text(json.dumps(R,indent=2));Path('phase170_ppm_reserve_grammar.private.bin').write_bytes(z);print(json.dumps(R))
