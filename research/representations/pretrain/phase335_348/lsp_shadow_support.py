"""Exact Boolean decision geometry before numeric insertion shadow.

Same actual source effect DAG and row domains; positive arithmetic
replaced by support OR/AND, not a numerical model or score. Strict
positive old head reserve and proper actual kernels make source
reachable-row support exact. Boolean reverse path support includes
currently absent edges, paired shadow marks exactly one activation.

Use once per actual anchor; reuse actual cached support matrices if
admitted, otherwise exact subgraph recomputation. If no newly
reachable source-unused row under offered activation, there is no
such neutral-downstream route for this activation; NOT an exclusion
of other stochastic gains, further insertions, or other models.
"""
from fractions import Fraction as F
from joint_latent_parse import Arithmetic,Refused
from lsp_row_exposure import expose
from lsp_insertion_shadow import expose_shadow,covered,unused,overlaps
import latent_stack_effect_circuit as FX
from lsp_support_birth import Edit
from latent_stack_language import Tickets

class Support(Arithmetic):
    support_only=True
    def __init__(self,L):
        self.L=L;self.precision=None;self.C=None;self.zero=(0,0);self.one=(1,1)
    def bound(self,a,b):
        if not 0<=a<=b:raise ValueError("actual nonnegative directed support input")
        self.L.charge();return int(a>0),int(b>0)
    def number(self,x):return self.bound(x,x)
    def add(self,x,y):
        self.L.charge();return int(bool(x[0]or y[0])),int(bool(x[1]or y[1]))
    def mul(self,x,y):
        self.L.charge();return int(bool(x[0]and y[0])),int(bool(x[1]and y[1]))
    def div(self,x,y):
        if not y[0]:raise Refused("actual support denominator unresolved")
        self.L.charge();return x
    def sum(self,X):
        z=self.zero
        for x in X:z=self.add(z,x)
        return z

class Run:
    def __init__(self,T,M,L,*,ops=None,scope="input",owner_certified=False):
        if owner_certified is not True:raise ValueError("actual same complete positive source Trace")
        self.T=T;self.M=M;self.L=L;self.ops=None if ops is None else tuple(ops);self.scope=scope;self.A=Support(L);self.C=None;self.anchor=None;self.closed=False
        try:
            if T.quote()["dense"]<=L.cells-L.live:
                try:self.C=FX.Cache(T,M,self.A)
                except (Refused,MemoryError):self.C=None
            self.anchor=expose(T,M,self.A,ops=self.ops,scope=scope,cache=self.C,route="recompute",owner_certified=True,support_only=True)
        except BaseException:self.close();raise
    def close(self):
        if not self.closed:
            self.closed=True
            if self.anchor is not None:self.anchor.close()
            if self.C is not None:self.C.close()
            self.anchor=self.C=None
    def probe(self,D):
        if self.closed:raise ValueError("actual live anchor support proof")
        D.check(self.M);S=expose_shadow(self.T,self.M,D,self.A,ops=self.ops,scope=self.scope,cache=self.C,route="auto",owner_certified=True,support_only=True)
        return S
    def newly_reached(self,D,S):
        """Actual certified new row domains and possible output IDs;
        no ranking/likelihood from Boolean weights. Caller can use
        anchor exact support proof in neutral_stage."""
        if self.closed or not S.support_only or S.activation is not D or S.trace is not self.T:raise ValueError("actual same complete insertion support")
        self.anchor.check(self.M);S.check(self.M)
        for k,(T,R)in S.rows.items():
            if not T[0]or not covered(self.anchor,k)or not unused(self.anchor,k):continue
            i,kind,j=k
            # Selector overlap independent of proposed output state.
            z=next(iter(R),None)
            if z is None:continue
            e=Edit(i,kind,j,Tickets(((z,1),)))
            if overlaps(D,e):continue
            yield k,tuple(sorted(z for z,p in R.items()if p[0]))
