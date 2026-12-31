"""Exact aggregation of binary causal base to arbitrary finite block
classes. Cover/complement plans exploit source prefix cylinders;
no full 2^k categorical row when a smaller exact plan exists."""
from fractions import Fraction as F
from time import perf_counter
from collections import defaultdict

def cover(mask,k):
    N=1<<k
    if type(mask)is not int or not 0<=mask<1<<N:raise ValueError('class mask')
    out=[];Q=[((),0,N)]
    while Q:
        w,a,n=Q.pop();m=(mask>>a)&((1<<n)-1)
        if not m:continue
        if m==(1<<n)-1:out.append(w);continue
        if n==1:raise ArithmeticError('leaf mask')
        h=n//2;Q.append((w+(1,),a+h,h));Q.append((w+(0,),a,h))
    return tuple(sorted(out,key=lambda w:(len(w),w)))
def needed(words):
    return tuple(sorted({w[:i] for w in words for i in range(len(w))},key=lambda w:(len(w),w)))

class Cover:
    def __init__(self,mask,k):
        self.mask=mask;self.k=k;allmask=(1<<(1<<k))-1
        a=cover(mask,k);b=cover(allmask^mask,k);A=needed(a);B=needed(b)
        self.complement=len(B)<len(A) or len(B)==len(A) and len(b)<len(a)
        self.words=b if self.complement else a;self.nodes=B if self.complement else A
    def score(self,prob):
        """prob(hypothetical raw bit prefix) -> exact P(next bit=1),
        pure conditional base query at supplied source key."""
        v={():F(1)}
        for w in self.nodes:
            p=prob(w)
            if not isinstance(p,F) or not 0<=p<=1:raise ValueError('exact conditional bit law')
            z=v[w];v[w+(0,)]=z*(1-p);v[w+(1,)]=z*p
        q=sum((v[w] for w in self.words),F(0))
        return 1-q if self.complement else q
    def report(self):return dict(classes_bits=self.k,complement=self.complement,prefix_cylinders=len(self.words),conditional_queries=len(self.nodes))

class ContextMass:
    """A fixed base's declared sufficient current context key. Internal
    caches shared across raw prefixes with equal key, no native state.
    Exact block masks, base symbol lengths fixed externally. Pure
    prob(key,hyp_bit_prefix) uses immutable source counts and hypothetical
    causal context, never actual future bits.
    """
    def __init__(self,k,key,prob,*,cache_records=None):
        if type(k)is not int or k<=0:raise ValueError('positive block bit length')
        if cache_records is not None and (type(cache_records)is not int or cache_records<0):raise ValueError('cache cap')
        self.k=k;self.key=key;self.prob=prob;self.limit=cache_records;self.plans={};self.values={};self.p={};self.mass_calls=0;self.mass_hits=0;self.queries=0;self.query_hits=0;self.seconds=0
    def __call__(self,d,t,mask):
        start=perf_counter();k=self.key(d,t);z=k,mask;self.mass_calls+=1
        if z in self.values:self.mass_hits+=1;return self.values[z]
        if mask not in self.plans:self.plans[mask]=Cover(mask,self.k)
        q=self.plans[mask]
        def prob(w):
            a=k,w
            if a in self.p:self.query_hits+=1;return self.p[a]
            self.queries+=1;p=self.prob(k,w)
            if self.limit is None or len(self.p)+len(self.values)<self.limit:self.p[a]=p
            return p
        p=q.score(prob)
        if self.limit is None or len(self.p)+len(self.values)<self.limit:self.values[z]=p
        self.seconds+=perf_counter()-start;return p
    def report(self):
        return dict(block_bits=self.k,plans=tuple(q.report() for q in self.plans.values()),mass_calls=self.mass_calls,mass_hits=self.mass_hits,
            exact_conditional_base_queries=self.queries,shared_hyp_prefix_hits=self.query_hits,class_cache_records=len(self.values),
            conditional_cache_records=len(self.p),seconds=self.seconds)
