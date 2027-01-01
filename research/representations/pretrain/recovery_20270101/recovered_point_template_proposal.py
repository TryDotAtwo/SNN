"""Input-only source-born variable-arity raw residual template proposals.
Canonical consensus anchors from all actual observed length/byte incidence
cones (same grammar method as prior published template_offers). No
answer labels or manually chosen offsets at deployment; general LCS
route deferred if pair geometry cannot fit. Physical descriptor savings
are proposal priority, NOT learned likelihood or semantic exclusion.
"""
from recovered_source_base import fields,u
from collections import Counter,defaultdict
from functools import lru_cache
from pathlib import Path
import json,hashlib,time,resource,sys

def consensus(A):
    P=[];b=bytearray();hole=False
    for x in A:
        if x is None:
            if not hole:P.append(bytes(b));b.clear();hole=True
        else:b.append(x);hole=False
    P.append(bytes(b));return tuple(P)
def template_wire(A):return u(len(A))+b''.join(u(len(a))+a for a in A)
def bloblen(w):return len(u(len(w)))+len(w)
def match(A,w):
    if len(A)<2 or not w.startswith(A[0])or not w.endswith(A[-1])or len(w)<sum(map(len,A))+len(A)-1:return None
    end=len(w)-len(A[-1]);start=len(A[0]);V=[]
    # Internal anchors are nonempty. Greedy earliest valid anchor is
    # exact for existence with ordered nonoverlap nonempty holes: it
    # leaves all later positions at least as available as a later match.
    for a in A[1:-1]:
        k=w.find(a,start+1,end)
        if k<0:return None
        V.append(w[start:k]);start=k+len(a)
    if end<=start:return None
    V.append(w[start:end]);assert b''.join(x+y for x,y in zip(A,tuple(V)+(b'',),strict=True))==w
    return tuple(V)

def main(out):
    t=time.monotonic();I=fields();C=Counter(s for x,q in I for s in x.split(b'.') if s);D={};N={};P=defaultdict(set)
    for w,n in C.items():
        A=tuple(w)
        for x in set(A):P[x].add(w)
        for j,x in enumerate(A):
            k=(len(A),j,x)
            if k not in D:D[k]=A;N[k]=n
            else:D[k]=tuple(a if a==b else None for a,b in zip(D[k],A,strict=True));N[k]+=n
    T={consensus(A)for k,A in D.items()if N[k]>1};T={a for a in T if len(a)>1 and any(a) and all(a[1:-1])};distinct=len(C);V=tuple(C);by_prefix=defaultdict(list);by_suffix=defaultdict(list);pl={len(a[0])for a in T if a[0]};sl={len(a[-1])for a in T if a[-1]};PF={a[0]for a in T if a[0]};SF={a[-1]for a in T if a[-1]}
    for w in V:
        for k in pl:
            if k<=len(w)and w[:k]in PF:by_prefix[w[:k]].append(w)
        for k in sl:
            if k<=len(w)and w[-k:]in SF:by_suffix[w[-k:]].append(w)
    R=[]
    for a in T:
        P0=by_prefix[a[0]]if a[0]else V;Q=by_suffix[a[-1]]if a[-1]else V;J=P0 if len(P0)<=len(Q)else Q;D0={};hits=0;hole_len=Counter();role_repeat=Counter()
        for w in J:
            x=match(a,w)
            if x is None:continue
            hits+=C[w];z=1+sum(map(bloblen,x));raw=1+bloblen(w)
            if z<raw:D0[w]=z;hole_len.update({k:C[w]*n for k,n in Counter(map(len,x)).items()});role_repeat[len(set(x))<len(x)]+=C[w]
        fee=bloblen(template_wire(a));gain=sum(C[w]*(1+bloblen(w)-z)for w,z in D0.items())-fee
        if gain>0:R.append((gain,a,D0,hits,hole_len,role_repeat))
    R.sort(key=lambda r:(-r[0],template_wire(r[1])));B=next((r for r in R if len(r[1])>=3),None);best=R[0]if R else None
    def summary(r):return None if r is None else dict(desc_gain_bytes=r[0],arity=len(r[1])-1,template_bytes=len(template_wire(r[1])),matched_occurrences=r[3],distinct_paying_bodies=len(r[2]),paid_occurrences=sum(C[w]for w in r[2]),hole_lengths={str(k):v for k,v in sorted(r[4].items())},repeated_value_across_holes=r[5][True])
    if B is not None:Path(out+'.proposal.private.bin').write_bytes(template_wire(B[1]));Path(out+'.proposal.private.json').write_text(json.dumps({'anchors':[x.hex()for x in B[1]]}))
    Q=dict(scope='input-only complete offered raw length/byte consensus templates (arbitrary resulting arity), prior historical source period cuts; general LCS pool deferred not ruled out. Descriptor gain proposal only, no semantic/likelihood quality',distinct_bodies=distinct,source_bodies=sum(C.values()),consensus_groups=len(D),templates=len(T),positive_desc_proposals=len(R),best=summary(best),best_multihole=summary(B),lcs_pair_forecast=sum(len(v)*(len(v)-1)//2 for v in P.values()),seconds=time.monotonic()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path(out+'.json').write_text(json.dumps(Q,indent=2));return Q
if __name__=='__main__':print(json.dumps(main(sys.argv[1]),indent=2))
