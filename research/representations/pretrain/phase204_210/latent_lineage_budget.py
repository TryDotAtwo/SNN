"""Optional exact tied physical-rule feasibility before positive lineage joins.

Only fact variables have zero cost; all optional rule bits keep actual
shared physical indices. For positive Boolean lineage it is sufficient
to set every possible fact true when asking if any affordable proof
exists. Synchronous rule-only conjunction minimum avoids building a
large fact-conditioned BDD term known to be impossible under the actual
complete unprojected rule payload cap. No source data or execution.
"""
from joint_latent_parse import Refused

class Feasible:
    def __init__(self,D,facts,budget,L):
        self.D=D;self.facts=facts;self.B=budget;self.L=L;self.cap=budget.cap
        if self.cap is None:raise ValueError('actual finite physical rule payload cap')
        self.memo={};self.retained=0;self.calls=0;self.hits=0;self.omitted=0;self.refused=0
    def close(self):
        self.memo.clear()
        if self.retained:self.L.release(self.retained);self.retained=0
    def positive_fact_top(self,r):
        """Every input fact TRUE: monotonicity of positive lineage
        maximizes satisfiability, without asserting actual cooccurrence."""
        D=self.D
        while r>=2:
            self.L.charge();v,l,h=D.nodes[r]
            if v>=self.facts:break
            r=h
        return r
    @staticmethod
    def key(R):
        if 0 in R:return (0,)
        return tuple(sorted(set(R)-{1}))
    def minimum(self,R):
        L=self.L;n=3+3*len(R);L.take(n)
        try:return self._minimum(R)
        finally:L.release(n)
    def _minimum(self,R):
        D=self.D;cap=self.cap;L=self.L;self.calls+=1;L.charge(1+len(R))
        R=self.key(R)
        if not R:return 0
        if R==(0,):return cap+1
        old=self.memo.get(R)
        if old is not None:self.hits+=1;return old
        v=min(D.nodes[r][0]for r in R);i=v-self.facts
        if not 0<=i<self.B.n:raise ValueError('actual rule-only physical ID')
        L.charge(len(R));lo=tuple(D.nodes[r][1]if D.nodes[r][0]==v else r for r in R)
        x=self.minimum(lo);cost=self.B.cost[i]
        # High branch necessarily pays this actual physical rule once.
        # If low branch already no worse than its minimum possible
        # price, high cannot change exact optimal cost.
        if x>cost:
            hi=tuple(D.nodes[r][2]if D.nodes[r][0]==v else r for r in R)
            x=min(x,cap+1,cost+self.minimum(hi))
        # Exact result with saturation at cap+1; optional memo capacity
        # never changes a feasibility decision.
        n=2+len(R)
        if n<=self.L.cells-self.L.live and n<=self.L.L.cells-self.L.L.live:
            L.take(n);self.retained+=n;self.memo[R]=x
        return x
    def possible(self,roots):
        try:
            R=tuple(self.positive_fact_top(r)for r in roots)
            ok=self.minimum(R)<=self.cap
        except (Refused,RecursionError):
            # Optional proof route refusal: keep original term. Work and
            # elapsed time remain charged; no false exclusion.
            self.refused+=1;return True
        if not ok:self.omitted+=1
        return ok

