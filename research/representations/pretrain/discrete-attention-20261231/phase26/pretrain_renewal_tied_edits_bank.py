"""Cross-document exact priced tied-edit rankings without forming a global Fraction.
Uses the existing qrnn.Score/cmp exact interval+integer-fallback comparator.
Polynomial ratios are grouped across all supplied reset documents at the incumbent.
No new provider work, no new corpus.
"""
from fractions import Fraction as F
from collections import Counter
from math import prod
import renew_poly as P
import qrnn as Q

def power_score(terms,bits):
    """Z = log-likelihood multiplicative-factor score. bits may be signed."""
    s=Q.Score();s.N=0;s.S=-int(bits)
    for z,n in terms:
        z=F(z);assert z>=0 and isinstance(n,int) and n>=0
        if not n:continue
        if not z:return None
        if z.numerator!=1:s.Z[z.numerator]-=n
        if z.denominator!=1:s.Z[z.denominator]+=n
    return s
def cmp(a,b):
    if a is None:return -1 if b is not None else 0
    if b is None:return 1
    return Q.cmp(a,b)
class Bank:
    def __init__(self,families,old):
        self.old=F(old);self.poly=Counter();self.direct=[]
        self.log=Counter()
        for f in families:
            self.log['documents']+=1
            # In each ratio Z(x)/Z(old), the positive scalar factors cancel.
            assert f.f>0
            for p,c in f.poly.items():
                z=P.evaluate(p,self.old);assert z>0
                self.poly[tuple(a/z for a in p)]+=c
                self.log['polynomial_occurrences']+=c
            for E in f.parts:
                z=P.path_rows(E,self.old);assert z>0
                self.direct.append((E,z))
        self.log['unique_polynomial_factors']=len(self.poly)
        self.log['direct_components']=len(self.direct)
    def terms(self,x):
        for p,n in self.poly.items():yield P.evaluate(p,x),n
        for E,z in self.direct:yield P.path_rows(E,x)/z,1
    def upper(self,a,b):
        for p,n in self.poly.items():yield P.bounds(p,a,b)[1],n
        for E,z in self.direct:
            R=[{v:P.constant(P.bounds(w,a,b)[1])for v,w in row.items()}for row in E]
            yield P.path_rows(R,0)/z,1
    def fraction(self,x,bits=0):
        return prod(z**n for z,n in self.terms(x))*F(2)**(-bits)
    def score(self,x,bits=0):return power_score(self.terms(x),bits)
    def upper_score(self,a,b,bits=0):return power_score(self.upper(a,b),bits)
    def best(self,xs,bits,initial_index=None,use_bounds=True):
        """Return exact winner with smallest index on tie; all points are legal.
        No fixed cap: even difficult equality reaches exact integer fallback.
        For a capped production policy, preserve incumbent and report unresolved.
        """
        xs=tuple(map(F,xs));assert xs and all(a<b for a,b in zip(xs,xs[1:])) and len(bits)==len(xs)
        assert all(isinstance(b,int)for b in bits)
        if use_bounds:
            from renew_opt import choose_logconcave
            z=choose_logconcave(self,xs,bits)
            if z is not None:return z
        i=0 if initial_index is None else initial_index;best=i;score=self.score(xs[i],bits[i]);seen={i}
        todo=[(0,len(xs)-1)];nodes=covered=0
        while todo:
            a,b=todo.pop();nodes+=1
            if a==b and a in seen:continue
            if use_bounds:
                u=self.upper_score(xs[a],xs[b],min(bits[a:b+1]));c=cmp(u,score)
                if c<0 or (c==0 and a>=best):
                    covered+=b-a+1-sum(a<=v<=b for v in seen);continue
            m=(a+b)//2
            if m not in seen:
                s=self.score(xs[m],bits[m]);c=cmp(s,score);seen.add(m)
                if c>0 or (c==0 and m<best):best=m;score=s
            if m<b:todo.append((m+1,b))
            if a<m:todo.append((a,m-1))
        assert len(seen)+covered==len(xs)
        return best,score,dict(point_evals=len(seen),interval_nodes=nodes,pruned_points=covered,**self.log)

def coordinate(corpus,edit,values,use_bounds=True):
    ref=corpus.ref;old=ref.incumbent(edit);x0=ref.at(edit,old)
    grid=[ref.at(edit,v)for v in values];bits=[8*ref.wire_delta(edit,v)for v in values]
    B=Bank(corpus.families(edit,values),x0)
    initial=values.index(old)if old in values else None
    i,s,L=B.best(grid,bits,initial,use_bounds)
    return values[i],s,L

def best_single(corpus,menus,use_bounds=True):
    """True finite menu best single replacement; accepts strict priced gain only.
    May be called on any actual candidate cells (not required likelihood-active).
    Includes the unchanged checkpoint with ratio exactly one.
    """
    score=power_score((),0);winner=None;trace=[]
    for edit,values in menus.items():
        v,s,L=coordinate(corpus,edit,values,use_bounds)
        trace.append((edit,v,L))
        if cmp(s,score)>0:winner=(edit,v);score=s
    return winner,score,trace
