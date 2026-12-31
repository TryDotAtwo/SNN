"""Constructed exact arbitrary marker quotient controls; no corpus."""
from marker_index import *
from collections import defaultdict
from itertools import product
import json,sys,resource
from time import perf_counter
lib=sys.argv[1]if len(sys.argv)>1 else './libmarker_index.so'
t=perf_counter();checks=0;reports=[]
raw=b'\x00ababa\xffabaabab\x00';N=len(raw)
tariff=tuple((1<<63)+i if i%3==0 else i*i for i in range(N+1))
allowed=tuple((3*i+1)%9 for i in range(N+1))
for resets in ((),(7,)):
    cuts=(0,)+resets+(N,)
    M={raw[i:j]for a,b in zip(cuts,cuts[1:])for i in range(a,b)for j in range(i+1,b+1)}
    for direction in ('end','start'):
        I=MarkerIndex(lib,raw,resets=resets,tariff=tariff,memory=1<<24,direction=direction)
        def ep(w):
            z=raw_ends(raw,w,resets)
            return z if direction=='end'else tuple(x-len(w)for x in z)
        E={w:ep(w)for w in M};G=defaultdict(set);S=defaultdict(set)
        for w,e in E.items():
            v=I.lookup(w);assert v is not None;G[e].add(w);S[v].add(w)
        assert {frozenset(v)for v in G.values()}=={frozenset(v)for v in S.values()}
        C=list(I.scan(output_memory=216));assert I.scan_stats['complete']
        assert {q.state for q in C}==set(S)
        owner=I.owners(memory=1<<20)
        for p in range(N+1):
            z=[q for q in C if p in I.ends(q)]
            assert owner[p]==(max(z,key=lambda q:q.minlen).state if z else 0)
        assert sum(q.owner_count for q in C)==N
        Q=[];want=[]
        for q in C:
            words=S[q.state];e=E[next(iter(words))]
            assert I.ends(q)==e and q.count==len(e)and q.tariff==sum(tariff[x]for x in e)
            assert {len(w)for w in words}==set(range(q.minlen,q.maxlen+1))
            assert {I.marker(q,k)for k in range(q.minlen,q.maxlen+1)}==words
            w,z=I.minimum(q);assert z==min(map(field,words),key=lambda z:(len(z),z))
            # Arbitrary nonmonotone physical codec (fixed external context).
            def pack(w):return bytes([len(w)%3])+w[:len(w)%2]
            assert I.minimum(q,pack=pack)[1]==min(map(pack,words),key=lambda z:(len(z),z))
            intervals=I.eligible_intervals(q,allowed)
            assert tuple(k for a,b in intervals for k in range(a,b+1))==tuple(range(q.minlen,q.maxlen+1))
            for a,b in intervals:assert all(tuple(p for p in e if allowed[p]>=k)==tuple(p for p in e if allowed[p]>=a)for k in range(a,b+1))
            for l in range(q.minlen,q.maxlen+1):
                x=[p for p in e if allowed[p]>=l];Q.append((q.state,l));want.append((len(x),sum(tariff[p]for p in x)))
            checks+=len(words)
        got,mem=I.threshold(Q,allowed,memory=1<<24);assert got==tuple(want)
        # Fully exact support screen, count restriction accounted separately.
        price=17;other=3;target=50;D=list(I.scan(output_memory=144,screen=True,min_count=2,price=price,other_min_bytes=other,target=target))
        assert {q.state for q in D}=={q.state for q in C if q.count>=2 and q.tariff-price*(q.minimum_literal_fee+other)>target}
        assert I.scan_stats['menu_filtered']+I.scan_stats['bound_excluded']+len(D)==len(C)
        # Any representative in distinct intersecting classes preserves
        # longest chronological suffix winner, in end mode only.
        if direction=='end':
            rows={(0,b''):-1}
            for q in C:
                w=I.marker(q,q.maxlen);rows[0,w]=q.state
                if q.maxlen>q.minlen:rows[0,I.marker(q,q.minlen)]=-2
            rr,mp=quotient_suffix_rows(I,rows,decoder_resets=resets)
            for p in range(N+1):
                d0=max((w for (s,w)in rows if not w or p in raw_ends(raw,w,resets)),key=len)
                d1=max((w for (s,w)in rr if not w or p in raw_ends(raw,w,resets)),key=len)
                assert rows[0,d0]==rr[0,d1]
            for p in range(N+1):
                z=[q for q in C if p in I.ends(q)]
                if z:
                    assert max(z,key=lambda q:q.minlen).state==max(z,key=lambda q:q.maxlen).state
        assert I.lookup(b'\x01\x02\x03')is None
        reports.append(dict(direction=direction,resets=len(resets),classes=len(C),distinct_strings=len(M),threshold_queries=len(Q),threshold_named=mem,index=I.stats))
        I.close()
    for w in M:
        C0=CausalMarker(w);z=[]
        for j,c in enumerate(raw):
            if j in resets:C0.reset()
            if C0.push(c):z.append(j+1)
        assert tuple(z)==raw_ends(raw,w,resets)
# Same source endpoint fiber does not imply same future marker language.
I=MarkerIndex(lib,b'ab',memory=1<<20)
assert I.lookup(b'b')==I.lookup(b'ab') and raw_ends(b'b',b'b')!=raw_ends(b'b',b'ab')
I.close()
# No marker-length cap above fixed byte ABI; materialize one long candidate.
w=b'a'*513;I=MarkerIndex(lib,w,memory=1<<20)
q=I.info(I.lookup(w));assert q.minlen==q.maxlen==len(w)and I.marker(q)==w and I.ends(q)==(len(w),)
I.close()
try:MarkerIndex(lib,b'abc',memory=1);raise AssertionError("cap")
except Refuse:pass
print(json.dumps(dict(status='PASS',string_parity=checks,runs=reports,long_marker=513,seconds=perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)))
