"""Exact ordered first/last latent COPY endpoint mass, no target labels.
Each segmentation DAG uses a denominator per byte boundary; arc integer
mass includes all intervening denominator factors. First/last copy joint
represented by same-copy diagonal + grouped boundary outer products.
"""
from raw_query_copy import CP,Frame
from collections import Counter
from fractions import Fraction as F
from pathlib import Path
from time import perf_counter
from math import gcd
import json,base64,sys,resource

def arcs(frame,M):
    T=sum(M.row);_,lit,copy=M.row;V=sum(M.B);N=frame.count_intervals(M.K);q=frame.q
    if not N:N=1;lit+=copy;copy=0
    d=T*V*N;D=[1]
    for _ in q:D.append(D[-1]*d)
    L=[lit*M.B[b]*N for b in q];C=[[]for _ in range(len(q)+1)]
    if copy:
        for j in range(1,len(q)+1):
            for k,n in frame.hits[j]:
                if not M.K or k<=M.K:
                    i=j-k;C[j].append((i,copy*V*n*(D[j]//D[i+1]),q[i:j]))
    return L,C

def factor(L,C):
    n=len(L);prefix=[1];suffix=[0]*(n+1);suffix[-1]=1
    for w in L:prefix.append(prefix[-1]*w)
    for i in range(n-1,-1,-1):suffix[i]=L[i]*suffix[i+1]
    A=[Counter()for _ in range(n+1)];B=[Counter()for _ in range(n+1)];single=Counter()
    for j in range(1,n+1):
        for i,w,name in C[j]:
            A[j][name]+=prefix[i]*w
            B[i][name]+=w*suffix[j]
            single[name]+=prefix[i]*w*suffix[j]
    transfer=[]
    for i in range(n+1):
        Q=[0]*(n+1);Q[i]=1
        for j in range(i+1,n+1):
            Q[j]=Q[j-1]*L[j-1]+sum(Q[k]*w for k,w,name in C[j]if k>=i)
        transfer.append(Q)
    total=transfer[0][n];none=prefix[-1];one=sum(single.values());eq=one;multi=0;terms=0
    for j in range(n+1):
        if not A[j]:continue
        na=sum(A[j].values())
        for k in range(j,n+1):
            if not B[k]:continue
            w=transfer[j][k]
            if not w:continue
            nb=sum(B[k].values());multi+=w*na*nb
            X,Y=A[j],B[k]
            if len(X)>len(Y):X,Y=Y,X
            eq+=w*sum(v*Y.get(name,0)for name,v in X.items());terms+=1
    assert total==none+one+multi and 0<=eq<=one+multi<=total
    return dict(total=total,none=none,one=one,multi=multi,diag=eq,terms=terms,first_names=sum(map(len,A)),last_names=sum(map(len,B)))

def ccp_arcs(cf,M):
    q=cf.Q;N=cf.f.count_intervals(M.K);T=M.a+M.b;D=[1];L=[];C=[[]for _ in range(len(q)+1)]
    if not N or not M.b:
        return [l for d,s,l in cf.rows[:-1]],C
    for d,s,l in cf.rows[:-1]:D.append(D[-1]*d*T*N);L.append(M.a*l*N)
    for j in range(1,len(q)+1):
        for k,n in cf.f.hits[j]:
            if not M.K or k<=M.K:
                i=j-k;d,s,l=cf.rows[i]
                C[j].append((i,M.b*(d-s)*n*(D[j]//D[i+1]),q[i:j]))
    return L,C
def main(i,cp,out):
    z=Path(cp).read_bytes();t=perf_counter();rows=[];tot_terms=0;means=[F(0)]*3;maxbits=0
    QCC=z[:4]==b'QCC1' or z[:4]==b'QCT1'
    if QCC:
        from raw_query_context_copy import ContextFrame,Model
        from raw_query_context import decode
        M=Model.read(z);T=decode(M.base)
    else:M=CP.unpack(z)
    for s in open(i):
        r=json.loads(s);assert set(r)=={'id','source','query'};x,q=(base64.b64decode(r[k],validate=True)for k in ('source','query'))
        if QCC:cf=ContextFrame(x,q,T);F0=factor(*ccp_arcs(cf,M))
        else:F0=factor(*arcs(Frame(x,q),M))
        total=F0['total'];h0=F(F0['diag'],total);h1=F(total-F0['none'],total);h2=F(F0['multi'],total)
        for k,v in enumerate((h0,h1,h2)):means[k]+=v
        rows.append((r['id'],str(h0),str(h1),str(h2)));tot_terms+=F0['terms'];maxbits=max(maxbits,total.bit_length())
    R=dict(scope='input-only first/last segmentation posterior, no-copy failure, same-spelling diagonal; no end labels',rows=len(rows),model_bytes=len(z),mean_diag=float(means[0]/len(rows)),mean_any_copy=float(means[1]/len(rows)),mean_multi_copy=float(means[2]/len(rows)),outer_terms=tot_terms,max_integer_bits=maxbits,seconds=perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    Path(out+'.private.json').write_text(json.dumps(rows));Path(out+'.json').write_text(json.dumps(R,indent=2));print(json.dumps(R))
if __name__=='__main__':main(*sys.argv[1:])
