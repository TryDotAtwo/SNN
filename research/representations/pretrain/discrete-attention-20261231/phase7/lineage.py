"""Diagnostic birth/copy ancestry under fitted raw spelling model, not semantic coreference."""
from collections import defaultdict
from itertools import product
from functools import lru_cache
import math
from affix_edges import measures,ID,dec,applyrule
def lse(v):
    mx=max(v,default=-math.inf)
    return mx+math.log(math.fsum(math.exp(x-mx) for x in v)) if mx>-math.inf else mx
def lineage(m,rows,doc):
    rules=[(ID,m['identity_gate'])]+[(dec(r),k) for r,k in m['layers']]
    forms=[defaultdict(list) for x in rules];den=[0]*len(rules);hist=[];atoms=[]
    for w,end,lp in measures(rows,doc,set(m['mask'])):
        if not end or not w:continue
        logbeta=0.;terms=defaultdict(list)
        for j in reversed(range(len(rules))):
            r,k=rules[j]
            if den[j] and k:
                mass=logbeta+math.log(k/256)-math.log(den[j]);logbeta+=math.log1p(-k/256)
                for i in forms[j].get(w,()):terms[i].append(mass)
        terms[-1].append(logbeta+lp)
        sums={a:lse(ws) for a,ws in terms.items()};tot=lse(sums.values());post={a:math.exp(x-tot) for a,x in sums.items()}
        t=len(hist);hist.append(post);atoms.append(w)
        for j,(r,k) in enumerate(rules):
            v=applyrule(r,w)
            if v is not None:forms[j][v].append(t);den[j]+=1
    return hist,atoms
def pair_matrix(post):
    p=[]
    for j,d in enumerate(post):
        col=[]
        for i in range(j):
            col.append(sum(v*p[max(i,a)][min(i,a)] for a,v in d.items() if a>=0))
        col.append(1.);p.append(col)
    return p
def joint_equalities(post, constraints):
    """Exact demanded co-cluster events on independent backward parent forest (time can be exponential in query width)."""
    def canonical(pairs):
        uf={}
        def root(x):
            while x in uf:x=uf[x]
            return x
        vs=set()
        for a,b in pairs:
            vs.update((a,b));a,b=root(a),root(b)
            if a!=b:uf[max(a,b)]=min(a,b)
        components=defaultdict(list)
        for a in vs:components[root(a)].append(a)
        return tuple(sorted(tuple(sorted(g)) for g in components.values() if len(g)>1))
    @lru_cache(None)
    def solve(groups):
        if not groups:return 1.
        j=max(g[-1] for g in groups)
        ans=0.
        for a,w in post[j].items():
            if a<0:continue # a fresh latest component cannot equal ANY strictly earlier occurrence
            pairs=[]
            for g in groups:
                k=g[0]
                for b in g[1:]:pairs.append((k,a if b==j else b))
            ans+=w*solve(canonical(pairs))
        return ans
    return solve(canonical(constraints))
def brute(post,pairs):
    z=0.
    for row in product(*(list(x.items()) for x in post)):
        p=1.;roots=[]
        for j,(a,v) in enumerate(row):
            p*=v;roots.append(j if a<0 else roots[a])
        if all(roots[a]==roots[b] for a,b in pairs):z+=p
    return z
