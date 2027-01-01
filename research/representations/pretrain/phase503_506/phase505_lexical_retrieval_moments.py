"""Complete actual lexical occurrence salience contraction (direct retrieval
control). Query fragment identity frequencies, divided across all actual
context body aliases; normalized mass on physical source bodies. All spans
and actual inverse target hits populate per-body additive read moments.
No chosen neighborhood/window, no answer-derived anchors.
"""
from pathlib import Path
from fractions import Fraction as F
from collections import Counter
from bisect import bisect_right
import pickle,time,json,resource,sys
from phase429_natural_raw_ppm import fields
from causal_native_package import Reader

def main(sec):
 st=time.monotonic();I=fields();S,M=pickle.load(open('phase500_content_count_moments.private.bin','rb'));r=Reader(Path('phase445_natural_segment_birth.cp.private.bin').read_bytes());assert r.raw(4)==b'RSB1';d=r.uint(); C=Counter();out=[]
 def add(a,b):return a[0]+b[0],a[1]+b[1]
 def mul(a,b):return a[0]*b[0]//S,(a[1]*b[1]+S-1)//S
 def sm(x):return sum(l for k,l,h in x),sum(h for k,l,h in x)
 zero=(0,0)
 with open('phase504_all_span_block_factors.private.bin','rb')as fi:
  S1,N=pickle.load(fi);assert S==S1==1<<44;assert N==len(I)
  for ix,(c,q,y)in enumerate(I):
   i,comps,qt,tc,H,D,P,V,w=pickle.load(fi);assert ix==i;W=c.split(bytes((d,)));Q=q.split(bytes((d,)));n=len(W);freq=Counter(W);qf=Counter(Q);total=sum(qf[k]for k in freq);anchors=tuple(F(qf[x],freq[x]*total) if total else F(0) for x in W);assert sum(anchors,F(0))==bool(total)
   C['anchor_fields']+=bool(total);C['positive_anchors']+=sum(a>0 for a in anchors);C['bodies']+=n
   Z=[zero]*n;Y=[[0,0]for _ in range(n+1)];context=zero
   for blocks,hits in comps:
    assert len(blocks)==n;T=[zero]*(n+1)
    for j in range(n-1,-1,-1):
     a,b,k,A,B,Cj,Dj=blocks[j];T[j]=add(sm(B),mul(Cj,T[j+1]))
    f=zero
    for j,(a,b,k,A,B,Cj,Dj)in enumerate(blocks):
     term=add(sm(Dj),mul(f,sm(B)));f=add(sm(A),mul(f,Cj));Z[j]=add(Z[j],add(term,mul(f,T[j+1])));context=add(context,term)
    cuts=tuple(a for a,b,k,A,B,Cj,Dj in blocks)
    for s,e,l,h in hits:
     # Source body cut domains partition all cuts [a,b], including
     # leading/trailing empty body. Span starts/ends in these exact cuts.
     u=bisect_right(cuts,s)-1;v=bisect_right(cuts,e)-1;assert 0<=u<=v<n
     Y[u][0]+=l;Y[u][1]+=h;Y[v+1][0]-=l;Y[v+1][1]-=h;C['target_physical_hits']+=1
   h0=h1=0;HY=[]
   for j in range(n):
    h0+=Y[j][0];h1+=Y[j][1];assert 0<=h0<=h1;HY.append((h0,h1));assert h0<=Z[j][1]
   # independent all-type sum in Phase500 equality; H total per body
   # is not H mass but visit moment, can exceed H.
   z0=sum(l for l,h in Z);z1=sum(h for l,h in Z);m=M[ix];t0=sum(l for k,l,h in m['expect']);t1=sum(h for k,l,h in m['expect']);assert max(z0,t0)<=min(z1,t1)
   assert max(context[0],m['context_mass'][0])<=min(context[1],m['context_mass'][1]);out.append((anchors,tuple(Z),tuple(HY),m['context_mass'],H,D,P,V,w));C['frames']+=1
   if (ix+1)%100==0:print(ix+1,dict(C),round(time.monotonic()-st,2),flush=True)
   if time.monotonic()-st>sec:raise TimeoutError
 Path('phase505_lexical_retrieval_moments.private.bin').write_bytes(pickle.dumps((S,out),protocol=5));R=dict(scope='complete actual TRAIN source direct lexical occurrence salience. Anchor exact raw identity and query frequency distributed over physical context aliases, normalized. Complete per-body prior and physical-hit visits with independent Phase500 total moment parity. No target used for anchors or heldout.',counts=dict(C),seconds=time.monotonic()-st,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,private_bytes=Path('phase505_lexical_retrieval_moments.private.bin').stat().st_size);Path('phase505_lexical_retrieval_moments.json').write_text(json.dumps(R,indent=2));print(R)
if __name__=='__main__':main(float(sys.argv[1]))
