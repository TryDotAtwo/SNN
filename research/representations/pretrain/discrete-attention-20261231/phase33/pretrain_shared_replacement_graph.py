"""Exact shared edit of normalized dyadic factors on arbitrary finite factor graph.
Positive univariate rational messages with normalizer-signature LCM lift.
Generic finite graph query, not a specific neural architecture or data source.
"""
from fractions import Fraction as F
from collections import Counter,defaultdict
from dataclasses import dataclass
from itertools import product
from math import prod
import mixture_power as P

ZERO=()
ONE=((0,F(1)),)
def poly(items):
    Z=defaultdict(F)
    for k,v in items:
        assert isinstance(k,int)and k>=0
        Z[k]+=F(v)
    return tuple(sorted((k,v)for k,v in Z.items()if v))
def split(p):
    assert p and all(c>0 for k,c in p)
    k,c=p[0]
    return k,c,tuple((i-k,t/c)for i,t in p)
def scale(p,c):
    c=F(c)
    return tuple((k,c*v)for k,v in p if c)
def peval(p,x):
    x=F(x);assert x>0
    if not p:return F(0)
    # Sparse Horner, exponents actual source, no dense zero fill.
    k,v=p[-1];z=v
    for j,w in reversed(p[:-1]):
        z=z*x**(k-j)+w;k=j
    return z*x**k
class Limit(Exception):pass
class Arithmetic:
    """Coefficient-operation cap (not a physical RAM or wall-time cap).
    All attempted work counted, incomplete symbolic compiler can be abandoned.
    """
    def __init__(self,budget=None):
        self.budget=budget;self.log=Counter();self.powers={}
    def charge(self,n,key):
        assert n>=0
        if self.budget is not None and self.log['coeff_work']+n>self.budget:
            self.log['refused_coeff_work']+=n
            raise Limit
        self.log['coeff_work']+=n;self.log[key]+=n
    def see(self,p):
        self.log['largest_poly_terms']=max(self.log['largest_poly_terms'],len(p))
        self.log['largest_poly_degree']=max(self.log['largest_poly_degree'],p[-1][0]if p else 0)
        self.log['largest_coeff_bits']=max(self.log['largest_coeff_bits'],
               max((max(abs(v.numerator).bit_length(),v.denominator.bit_length())for k,v in p),default=0))
        return p
    def add(self,a,b):
        if not a:return b
        if not b:return a
        self.charge(len(a)+len(b),'add_terms')
        return self.see(poly(a+b))
    def mul(self,a,b):
        if not a or not b:return ZERO
        if a==ONE:return b
        if b==ONE:return a
        self.charge(len(a)*len(b),'mul_pairs')
        return self.see(poly((i+j,x*y)for i,x in a for j,y in b))
    def power(self,p,n):
        assert n>=0
        key=p,n
        if key in self.powers:
            self.log['power_cache_hits']+=1;return self.powers[key]
        v=ONE
        if n:
            if n==1:v=p
            elif n%2:v=self.mul(p,self.power(p,n-1))
            else:
                h=self.power(p,n//2);v=self.mul(h,h)
        self.powers[key]=v;return v

@dataclass(frozen=True)
class Rat:
    p:tuple       # positive sparse polynomial or ZERO
    d:tuple=()    # tuple of (monic-in-first-coefficient positive poly,count)
    def __post_init__(self):
        def ok(p):
            return all(isinstance(k,int)and k>=0 and c>0 for k,c in p)and tuple(k for k,c in p)==tuple(sorted(set(k for k,c in p)))
        assert ok(self.p)
        assert all(s and ok(s) and s[0][1]==1 and s!=ONE and isinstance(m,int)and m>0 for s,m in self.d)
        assert tuple(s for s,m in self.d)==tuple(sorted(set(s for s,m in self.d)))
    @classmethod
    def from_poly(cls,p):
        return cls(p,())
    @classmethod
    def constant(cls,c):
        return cls(poly(((0,F(c)),)),())
    @classmethod
    def mono(cls,c,e):
        c=F(c);assert c>=0
        if not c:return cls(ZERO)
        return cls(((e,c),),())if e>=0 else cls(((0,c),),((((-e,F(1)),),1),))
RZERO=Rat(ZERO)
RONE=Rat(ONE)
def row(options,selected):
    """A normalized conditional outcome/group.
    options = sequence of (positive or zero coefficient, integer shared slope).
    selected indexes disjoint primitive outcomes in the queried group.
    Each option weight c*x**s, x=2**edit > 0. Gauge min supported slope.
    """
    options=tuple((F(c),s)for c,s in options);S=tuple(selected)
    assert options and all(c>=0 and isinstance(s,int)for c,s in options)
    assert len(set(S))==len(S)and all(0<=j<len(options)for j in S)
    assert any(c>0 for c,s in options),"normalizer must be positive"
    g=min(s for c,s in options if c)
    Z=poly((s-g,c)for c,s in options if c);Y=poly((options[j][1]-g,options[j][0])for j in S if options[j][0])
    if not Y:return RZERO
    c=Z[0][1];Z=scale(Z,1/c);Y=scale(Y,1/c)
    if Z==ONE:return Rat(Y)
    if Y==Z:return RONE
    return Rat(Y,((Z,1),))

class Rational:
    def __init__(self,budget=None):
        self.a=Arithmetic(budget);self.log=self.a.log
        self.cache={}
    @staticmethod
    def clean(p,D):
        if not p:return RZERO
        D=Counter({s:m for s,m in D.items()if m})
        # Cheap exact cancellation of a whole denominator factor (up to
        # scalar), notably summing all outcomes of one normalized row.
        if D:
            c=p[0][1];s=scale(p,1/c)
            if s in D:
                D[s]-=1
                if not D[s]:del D[s]
                p=((0,c),)
        return Rat(p,tuple(sorted(D.items())))
    def mul(self,u,v):
        if not u.p or not v.p:return RZERO
        if u==RONE:return v
        if v==RONE:return u
        key=('m',u,v) if (u.p,u.d)<=(v.p,v.d)else('m',v,u)
        if key in self.cache:
            self.log['rat_cell_cache_hits']+=1;return self.cache[key]
        d=Counter(dict(u.d));d.update(dict(v.d))
        z=self.clean(self.a.mul(u.p,v.p),d);self.cache[key]=z
        return z
    def add(self,u,v):
        if not u.p:return v
        if not v.p:return u
        key=('a',u,v)if (u.p,u.d)<=(v.p,v.d)else('a',v,u)
        if key in self.cache:
            self.log['rat_cell_cache_hits']+=1;return self.cache[key]
        a,b=Counter(dict(u.d)),Counter(dict(v.d));d=a|b
        p,q=u.p,v.p
        for s,n in (d-a).items():p=self.a.mul(p,self.a.power(s,n))
        for s,n in (d-b).items():q=self.a.mul(q,self.a.power(s,n))
        z=self.clean(self.a.add(p,q),d);self.cache[key]=z
        self.log['largest_normalizer_signatures']=max(self.log['largest_normalizer_signatures'],len(z.d))
        self.log['largest_normalizer_multiplicity']=max(self.log['largest_normalizer_multiplicity'],sum(n for s,n in z.d))
        return z
    @property
    def zero(self):return RZERO
    @property
    def one(self):return RONE
    def leaf(self,r):return r

class Numeric:
    def __init__(self,x):
        self.x=F(x);assert self.x>0
        self.log=Counter();self.cache={};self.polys={}
    def ev(self,p):
        if p not in self.polys:self.polys[p]=peval(p,self.x);self.log['leaf_polynomial_terms']+=len(p)
        return self.polys[p]
    def leaf(self,r):
        if r not in self.cache:
            z=self.ev(r.p)
            for p,m in r.d:z/=self.ev(p)**m;self.log['leaf_denominator_powers']+=1
            self.cache[r]=z
        return self.cache[r]
    def see(self,z):
        self.log['largest_value_bits']=max(self.log['largest_value_bits'],max(abs(z.numerator).bit_length(),z.denominator.bit_length()))
        return z
    def add(self,a,b):self.log['scalar_adds']+=1;return self.see(a+b)
    def mul(self,a,b):self.log['scalar_muls']+=1;return self.see(a*b)
    zero=F(0);one=F(1)

@dataclass
class Factor:
    scope:tuple
    values:dict

class Graph:
    """Finite nonnegative weight query, not automatically a normalized BN.
    Domains can be restricted by observed evidence; all latent assignments
    counted once. A proper directed normalized graph gives raw likelihood;
    an undirected graph requires division by its full partition.
    """
    def __init__(self,domains,factors,leaf_check=None,leaf_cost=None,neutral=RONE):
        if leaf_check is None:leaf_check=lambda r:isinstance(r,Rat)
        if leaf_cost is None:leaf_cost=lambda r:len(r.p)+sum(len(p)+1 for p,m in r.d)
        self.dom={v:tuple(A)for v,A in domains.items()}
        assert all(A and len(set(A))==len(A)for A in self.dom.values())
        self.factors=list(factors)
        V=set(self.dom)
        for f in self.factors:
            assert len(set(f.scope))==len(f.scope)and set(f.scope)<=V
            for b in product(*(self.dom[v]for v in f.scope)):assert leaf_check(f.values[b])
        seen=set().union(*(set(f.scope)for f in self.factors))
        for v in self.dom:
            if v not in seen:self.factors.append(Factor((v,),{(x,):neutral for x in self.dom[v]}))
        self.refs=tuple(self.dom)
        self.schedule=[];self.scope={i:tuple(f.scope)for i,f in enumerate(self.factors)}
        self.estimate=Counter();active=set(self.scope);rest=list(self.dom);next_id=len(self.scope)
        # Greedy min bag assignment count, actual input domain sizes.
        while rest:
            def bag(v):
                I=tuple(sorted(i for i in active if v in self.scope[i]))
                H=set().union(*(set(self.scope[i])for i in I));J=tuple(u for u in self.refs if u in H)
                return I,J,prod(len(self.dom[u])for u in J)
            v=min(rest,key=lambda v:bag(v)[-1]);I,J,c=bag(v);rest.remove(v)
            R=tuple(u for u in J if u!=v);out=next_id;next_id+=1
            self.scope[out]=R;self.schedule.append((v,I,J,R,out))
            active.difference_update(I);active.add(out)
            self.estimate['scalar_scheduled_ops']+=c*(len(I)+1)
            self.estimate['largest_bag_cells']=max(self.estimate['largest_bag_cells'],c)
        self.final=tuple(sorted(active))
        self.estimate['scalar_scheduled_ops']+=len(self.final)
        unique=set(f.values[b]for f in self.factors for b in product(*(self.dom[v]for v in f.scope)))
        self.estimate['leaf_terms']=sum(leaf_cost(r)for r in unique)
        self.estimate['source_cells']=sum(prod(len(self.dom[v])for v in f.scope)for f in self.factors)
    def run(self,semiring):
        S={i:{b:semiring.leaf(f.values[b])for b in product(*(self.dom[v]for v in f.scope))}
           for i,f in enumerate(self.factors)}
        L=semiring.log
        L['peak_live_cells']=max(L['peak_live_cells'],sum(len(f)for f in S.values()))
        for v,I,J,R,out in self.schedule:
            pos={u:j for j,u in enumerate(J)}
            selectors=[tuple(pos[u]for u in self.scope[i])for i in I]
            rpos=tuple(pos[u]for u in R)
            T={}
            for a in product(*(self.dom[u]for u in J)):
                value=semiring.one
                for i,sel in zip(I,selectors):
                    value=semiring.mul(value,S[i][tuple(a[j]for j in sel)])
                b=tuple(a[j]for j in rpos)
                T[b]=semiring.add(T.get(b,semiring.zero),value)
                L['elimination_cells']+=1
            L['peak_live_cells']=max(L['peak_live_cells'],len(T)+sum(len(f)for f in S.values()))
            for i in I:del S[i]
            S[out]=T
        z=semiring.one
        for i in self.final:z=semiring.mul(z,S[i][()])
        return z
    def numeric(self,x):
        N=Numeric(x);z=self.run(N);return z,dict(N.log)
    def symbolic(self,r=None):
        R=Rational()if r is None else r;z=self.run(R);return z,dict(R.log)

def signed_score(rows,bits):
    """Exact product of likelihood/partition factors with signed powers."""
    T=[]
    for v,w in rows:
        v=F(v);assert isinstance(w,int)and v>=0
        if not w:continue
        if w<0:assert v>0,"zero partition is not a proper law";v=1/v;w=-w
        T.append((v,w))
    return P.product(T,bits)

class PathBounds:
    """Min/max log elasticity semiring on nonzero latent assignments.
    Addition selects extremal feasible paths; multiplication adds local
    scores. This encloses posterior mean without forming rational numerator.
    """
    zero=None
    one=(F(0),F(0))
    def __init__(self,lo,hi,budget):
        self.lo=F(lo);self.hi=F(hi);assert 0<self.lo<=self.hi
        self.budget=budget;self.log=Counter();self.cache={};self.m={}
    def mean(self,p,x):
        t=p,x
        if t not in self.m:
            self.budget.charge(2*len(p),'path_elasticity_terms')
            z=peval(poly((k,k*c)for k,c in p if k),x)/peval(p,x)
            self.m[t]=z
        return self.m[t]
    def leaf(self,r):
        if not r.p:return None
        if r not in self.cache:
            a,b=self.mean(r.p,self.lo),self.mean(r.p,self.hi)
            assert a<=b
            for p,m in r.d:
                x,y=self.mean(p,self.lo),self.mean(p,self.hi)
                assert x<=y;a-=m*y;b-=m*x
            self.cache[r]=a,b
        return self.cache[r]
    def add(self,u,v):
        self.budget.charge(1,'path_sum_bounds')
        if u is None:return v
        if v is None:return u
        return min(u[0],v[0]),max(u[1],v[1])
    def mul(self,u,v):
        self.budget.charge(1,'path_product_bounds')
        if u is None or v is None:return None
        return u[0]+v[0],u[1]+v[1]

def path_elasticity(graph,lo,hi,budget=None):
    """All-positive-x graph support is fixed. If sum positive, derivative of
    its log = posterior mean of latent path derivatives; hence enclosure.
    None means identically zero marginal on positive x."""
    A=Arithmetic()if budget is None else budget
    S=PathBounds(lo,hi,A);z=graph.run(S)
    return z,dict(S.log)
