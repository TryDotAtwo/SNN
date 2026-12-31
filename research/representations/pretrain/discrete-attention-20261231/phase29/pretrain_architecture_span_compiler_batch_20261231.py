"""Output-sensitive versus shared chronological sweep for all exact shifted occurrence counts.
Depends on exact Archive from companion parser-free module; weight(e) fixed causal, nonnegative for probability use.
"""
from collections import defaultdict
from fractions import Fraction as F
from time import perf_counter
import random,json
def exactbatch(A,queries,weight):
    n=len(A.h);ans=[0]*len(queries);G=defaultdict(list);cnt=0;lookup=0
    for i,(s,l,h,d) in enumerate(queries):
        l=max(l,1);h=min(h,n)
        if s<0 or l>h:continue
        pieces=list(A.windows(s,l,h));count=sum(j-a for p,a,j in pieces);lookup+=len(pieces)
        if count:G[d].append((i,s,l,h,pieces,count));cnt+=count
    N=len(A.to)
    def nupd(i):
        k=0
        while i<=N:k+=1;i+=i&-i
        return k
    cost=[0]
    for s in A.pref[1:]:cost.append(cost[-1]+nupd(A.tin[s]+1))
    modes=[];swops=0;enops=0
    for d,R in sorted(G.items()):
        lo=min(r[2]for r in R);hi=max(r[3]for r in R);m=hi-lo+1
        # A transparent arithmetic-work proxy, not a wall-time or Bayesian cost optimum.
        # Scope common shape lookups already performed. Enumerate = occurrence weight eval + accumulation.
        H=sum(r[5]for r in R)
        S=3*m+(cost[hi]-cost[lo-1])+sum(2*(A.tout[s].bit_count()+A.tin[s].bit_count()+3)for i,s,l,h,_,c in R)
        if 2*H<=S:
            for i,s,l,h,parts,c in R:ans[i]=sum((weight(e-d)for p,a,b in parts for e in A.A[p][a:b]),0)
            modes.append(dict(shift=d,mode='enumerate',queries=len(R),reference_occurrence_count=H,declared_enum_work=2*H,declared_sweep_work=S));enops+=H
        else:
            B=[0]*(N+1);events=defaultdict(list)
            for i,s,l,h,_,c in R:events[l-1].append((i,s,-1));events[h].append((i,s,1))
            def update(j,val):
                while j<=N:B[j]+=val;j+=j&-j
            def prefix(j):
                z=0
                while j:z+=B[j];j-=j&-j
                return z
            # At lo-1 prior accumulator is empty; all requested sums start at least lo.
            for v in range(lo,hi+1):
                update(A.tin[A.pref[v]]+1,weight(v-d))
                for i,s,sgn in events.get(v,()):ans[i]+=sgn*(prefix(A.tout[s])-prefix(A.tin[s]))
            modes.append(dict(shift=d,mode='sweep',queries=len(R),reference_occurrence_count=H,declared_enum_work=2*H,declared_sweep_work=S));swops+=m
    return ans,dict(queries=len(queries),all_reference_occurrence_count=cnt,nonempty_range_nodes=lookup,selected_weight_calls=enops+swops,selected_enumerated_occurrences=enops,selected_swept_endpoints=swops,decisions=modes)
def checks(Archive):
    # Independent synthetic controls demonstrating both branches; never quality training.
    from random import Random
    g=Random(0);U=bytes(g.randrange(256)for i in range(4096))
    V=(b'abacaba'+b'd')*(4096//8)
    res=[]
    for raw in (U,V):
        t=perf_counter();A=Archive(raw,0);prep=perf_counter()-t;Q=[]
        # For every observed prefix and three displacement channels, request a raw suffix occurrence key selected by structural powers-of-two length.
        for n in range(1,len(raw)+1):
            for d in range(3):
                for l in (1,2,4,8):
                    if n>=l and n>d:
                        s=A.walk(raw[n-l:n]);Q.append((s,d+1,n,d))
        w=lambda e:1+raw[e-1] # exogenous arbitrary positive completion weight, no factorized shift basis.
        t=perf_counter();actual,info=exactbatch(A,Q,w);sec=perf_counter()-t
        t=perf_counter();ref=[A.weighted(s,l,h,w,d)for s,l,h,d in Q];refsec=perf_counter()-t
        assert actual==ref
        d=dict(**A.structure_cost(),**info,prep_s=prep,selected_s=sec,direct_reference_s=refsec,integer_checks=len(Q));res.append(d)
    return res
if __name__=='__main__':
    from pretrain_architecture_span_compiler_20261231 import Archive
    print(json.dumps(checks(Archive),sort_keys=True))
