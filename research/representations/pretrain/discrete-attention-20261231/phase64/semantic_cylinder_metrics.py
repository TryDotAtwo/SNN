"""Rigorous aggregate for a prospectively frozen prefix-free answer bank.
No raw input or labels acquired here. Pass gold index from evaluator only
after raw score production; do not feed reducer outputs back into the model.
"""
from fractions import Fraction as F
def val(x,s):
    m=x[s+'_m'];e=x[s+'_e']
    if type(m)!=int or m<0 or type(e)!=int:raise ValueError("dyadic endpoint")
    return F(m<<e)if e>=0 else F(m,1<<-e)
def bound(x):
    a,b=val(x,'lo'),val(x,'hi')
    if not 0<=a<=b:raise ValueError("interval")
    return a,min(F(1),b)
def case(scores,gold,*,prefix_free):
    """Exact interval algebra for bank, correct-bank mass, conditional bank
    sampling and independent-reset attempt counts. None gold means OOV;
    does not assert raw unbanked correct cylinder probability zero."""
    if not prefix_free or not scores:raise ValueError("disjoint candidate cylinders required")
    z=tuple(bound(x)for x in scores)
    zl=sum(x for x,y in z);zh=min(F(1),sum(y for x,y in z))
    if zl>zh:raise ValueError("inconsistent disjoint mass")
    if gold is not None and (type(gold)!=int or not 0<=gold<len(z)):raise ValueError("gold index")
    if gold is None:
        c=F(0),F(0);conditional=(F(0),F(0))if zl else None
    else:
        lo,hi=z[gold];wronglo=sum(x for j,(x,y)in enumerate(z)if j!=gold);wronghi=sum(y for j,(x,y)in enumerate(z)if j!=gold)
        c=lo,hi
        # Conditional-on-positive bank probability; if true positivity not
        # certified (zl=0) leave explicitly unresolved.
        conditional=None if not zl else (lo/(lo+wronghi)if lo else F(0),hi/(hi+wronglo)if hi else F(0))
    def inv(a,b):
        return (None,None)if not b else(F(1)/b,F(1)/a if a else None)
    return dict(bank=(zl,zh),correct_bank=c,conditional_correct_bank=conditional,
        attempts_valid=inv(zl,zh),attempts_correct_bank=inv(*c),oov=gold is None,
        raw_correct=c if gold is not None else None)
class Sum:
    """User chooses explicit dyadic precision. Mean rounding adds at most
    2^-bits absolute to either endpoint (not fitting, no arbitrary threshold).
    None endpoint for infinite/unresolved expectation is kept separately."""
    def __init__(self,bits):
        if type(bits)!=int or bits<0:raise ValueError("precision")
        self.S=1<<bits;self.l=self.h=self.n=self.unbounded_hi=self.unbounded_lo=0
    def add(self,x):
        a,b=x;self.n+=1
        if a is None:self.unbounded_lo+=1
        else:self.l+=(a*self.S).numerator//(a*self.S).denominator
        if b is None:self.unbounded_hi+=1
        else:
            q=b*self.S;self.h+=(q.numerator+q.denominator-1)//q.denominator
    def mean(self):
        if not self.n:raise ValueError("empty aggregate")
        return (None if self.unbounded_lo else F(self.l,self.S*self.n),
                None if self.unbounded_hi else F(self.h,self.S*self.n))
class Aggregate:
    def __init__(self,bits):
        self.a={k:Sum(bits)for k in('bank','correct_bank','conditional_correct_bank','attempts_valid','attempts_correct_bank')}
        self.n=self.oov=self.conditional_unresolved=0
    def add(self,scores,gold,*,prefix_free=True):
        x=case(scores,gold,prefix_free=prefix_free);self.n+=1;self.oov+=x['oov']
        if x['conditional_correct_bank']is None:self.conditional_unresolved+=1;x['conditional_correct_bank']=(F(0),F(1))
        for k,S in self.a.items():S.add(x[k])
        return x
    def result(self):
        fmt=lambda x:None if x is None else [str(x.numerator),str(x.denominator)]
        return dict(prompts=self.n,oov=self.oov,conditional_unresolved=self.conditional_unresolved,
            mean={k:[fmt(v)for v in S.mean()]for k,S in self.a.items()},
            unbounded_attempt_counts={k:S.unbounded_hi for k,S in self.a.items()if k.startswith('attempts')},
            scope='uniform prompt average; raw correct AND in candidate bank; OOV distinct; candidate prefix event not document STOP; attempts iid reset, no time claim')

