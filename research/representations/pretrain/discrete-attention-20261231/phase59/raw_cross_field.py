"""Exact text cross-field equality baseline with no tokens/semantic parser.
For every length k, count query spans that occur in source and total overlapping
source occurrence counts, computed by suffix automaton. Also query raw length
and source length. Fit all observed thresholds with actual minimum physical
wire and exact continuous readout upper; if possible evaluate paid add-one rows.
"""
from raw_lexical_odds import put,get,read_frames
from raw_substring_stump import row,factors
from raw_substring_upper import mle
from big_factor_log_intervals import bounded
from collections import Counter
from fractions import Fraction as F
from pathlib import Path
from time import perf_counter
import json,sys,resource

def equality_features(src,q):
    A=[{}];L=[0];P=[-1];C=[0];last=0
    for b in src:
        k=len(A);A.append({});L.append(L[last]+1);P.append(0);C.append(1);p=last
        while p>=0 and b not in A[p]:A[p][b]=k;p=P[p]
        if p>=0:
            j=A[p][b]
            if L[p]+1==L[j]:P[k]=j
            else:
                c=len(A);A.append(A[j].copy());L.append(L[p]+1);P.append(P[j]);C.append(0);P[j]=P[k]=c
                while p>=0 and A[p].get(b)==j:A[p][b]=c;p=P[p]
        last=k
    for i in sorted(range(1,len(A)),key=L.__getitem__,reverse=True):C[P[i]]+=C[i]
    # integer sums by exact length; all possible lengths, no cutoff.
    hit=[0]*(len(q)+1);total=hit.copy();maximum=hit.copy()
    for i in range(len(q)):
        s=0
        for j in range(i,len(q)):
            if q[j]not in A[s]:break
            s=A[s][q[j]];n=j-i+1;hit[n]+=1;total[n]+=C[s];maximum[n]=max(maximum[n],C[s])
    Z={(0,0):len(src),(1,0):len(q)}
    for n in range(1,len(q)+1):
        for kind,V in enumerate((hit,total,maximum),2):
            if V[n]:Z[kind,n]=V[n]
    return Z
def pack(S,Q,feature=None,rows=None):
    z=b'RCF1'+put(len(S))+b''.join(put(len(s))+s for s in S)
    if feature is None:return z+b'\x00'+b''.join(put(x)for x in Q)
    k,n,t=feature;return z+b'\x01'+put(k)+put(n)+put(t)+b''.join(put(x)for r in rows for x in r)
def fit(I,A):
    t=perf_counter();S=sorted(set(A));Y=[sum(1<<i for i,a in enumerate(A)if a==s)for s in S];M=(1<<len(A))-1;Q=row(M,Y);base=pack(S,Q);B=factors(M,Y,Q)
    Z=[equality_features(x['source'],x['query'])for x in I];keys=set().union(*(z.keys()for z in Z));D={}
    for k,n in sorted(keys):
        H={}
        for j,z in enumerate(Z):
            v=z.get((k,n),0);H[v]=H.get(v,0)|(1<<j)
        m=0
        for a in sorted(H,reverse=True):
            m|=H[a]
            if m==M:break
            f=(k,n,a);c=sum(len(put(j))for j in f)
            # feature info min physical fee for same support, exact in train.
            if m not in D or (c,f)<D[m]:D[m]=(c,f)
    possible=0;bestup=None;bestgain=None;bestwire=base;bestf=None;checks=0
    for m,(c,f) in D.items():
        U=B.copy();U.subtract(mle(M^m,Y));U.subtract(mle(m,Y))
        U[2]-=8*(len(pack(S,Q,f,[(1,)*len(S)]*2))-len(base))
        lo,hi,_=bounded(U.items(),F(1,4))
        if bestup is None or hi>bestup:bestup=hi
        if hi<=0:continue
        possible+=1
        L,R=row(M^m,Y),row(m,Y);w=pack(S,Q,f,(L,R));G=B.copy();G.subtract(factors(M^m,Y,L));G.subtract(factors(m,Y,R));G[2]-=8*(len(w)-len(base))
        l,u,_=bounded(G.items(),F(1,4));checks+=1
        if l>0 and (bestgain is None or l>bestgain[1]):bestgain=(l,u);bestwire=w;bestf=f
    return bestwire,dict(scope='raw cross-field equality TRAIN baseline (arbitrary lengths and all input-derived thresholds, one predicate)',rows=len(A),feature_keys=len(keys),distinct_nontrivial_masks=len(D),continuous_upper_positive_or_unresolved=possible,max_upper_bits=float(bestup),exact_paid_candidates=checks,best_gain=list(map(float,bestgain))if bestgain else None,best_feature=bestf,bytes=len(bestwire),baseline_bytes=len(base),seconds=perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
def control():
    src=b'aaaaaabac';q=b'abaab';Z=equality_features(src,q)
    for n in range(1,len(q)+1):
        C=[sum(src[j:j+n]==q[i:i+n]for j in range(len(src)-n+1))for i in range(len(q)-n+1)]
        assert tuple(Z.get((k,n),0)for k in (2,3,4))==(sum(x>0 for x in C),sum(C),max(C))
if __name__=='__main__':
    control()
    i,a,o=sys.argv[1:];I,A=read_frames(i,a);w,R=fit(I,A);Path(o+'.bin').write_bytes(w);Path(o+'.json').write_text(json.dumps(R,indent=2));print(json.dumps(R))
