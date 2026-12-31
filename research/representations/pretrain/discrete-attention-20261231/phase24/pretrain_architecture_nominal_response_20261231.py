"""Source-specific one-query response compiler for D-ticket rows over opaque, disjoint key/value names."""
from collections import Counter
from fractions import Fraction
from random import Random

def pick(tab,rng):
    z=rng.randrange(sum(tab.values()))
    for key,weight in tab.items():
        if z<weight:return key
        z-=weight
    raise ValueError
def key_cap(default,rows):
    n=len(rows);total=sum(default.values());assert total>0 and all(v>=0 and isinstance(v,int) for v in default.values())
    saved=Counter()
    for row in rows:
        assert all(v>=0 and isinstance(v,int) for v in row.values()) and sum(row.values())==total
        for v,c in row.items():saved[v]+=min(default.get(v,0),c)
    worst=max(((n*c-saved[v]+c-1)//c) for v,c in default.items() if c)
    mean=sum(n*c-saved[v] for v,c in default.items())/Fraction(total)
    return worst,mean

def ticket_compile(default,bindings,rng):
    # Distinct binding keys; rows have shared denominator and nonnegative integer counts; order may be
    # prefix/first-occurrence order. Never compare spellings except equality. No numeric ID sorting.
    # Exact after independent init for ONE query; compiling need not retain input all at once.
    j=pick(default,rng);b=default[j];U=rng.randrange(b);s=0;edges={}
    for k,row in bindings:
        d=max(0,b-row.get(j,0))
        if (U-s)%b<d:
            ex={v:c-default.get(v,0) for v,c in row.items() if c>default.get(v,0)}
            assert ex;edges[k]=pick(ex,rng)
        s=(s+d)%b
    return j,edges

def verify_ticket(default,rows):
    # Full rational integration over default and systematic rounding, positive excess retained analytically.
    n=len(rows);D=sum(default.values());T=[Counter() for _ in range(n+1)];K,E=key_cap(default,rows);kseen=0;emean=0
    for v,b in default.items():
        for u in range(b):
            p=Fraction(1,D);s=0;cnt=0;T[-1][v]+=p
            for i,row in enumerate(rows):
                d=max(0,b-row.get(v,0));hit=(u-s)%b<d;s=(s+d)%b
                if not hit:T[i][v]+=p;continue
                cnt+=1;exc={j:x-default.get(j,0) for j,x in row.items() if x>default.get(j,0)};N=sum(exc.values())
                for j,x in exc.items():T[i][j]+=p*Fraction(x,N)
            kseen=max(kseen,cnt);emean+=p*cnt
    assert kseen==K and emean==E
    for s,row in zip(T,[*rows,default]):assert s==Counter({j:Fraction(x,D) for j,x in row.items()})
    return {'sharp_worst_keys':K,'expected_keys':str(E),'supported_values':len(set(default).union(*[set(r) for r in rows])),'one_query_marginals_exact':True}

if __name__=='__main__':
    import json
    print(json.dumps(verify_ticket({'A':5,'B':3},[{'A':0,'B':4,'C':4},{'A':6,'B':2},{'A':2,'B':6},{'C':8}]),indent=2))
