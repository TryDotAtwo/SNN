"""Optional diagnostic collected DURING required decoded PST replay.

Fixed actual teacher-forced trace only. No new source traversal,
no gold state labels, no stochastic latent-state marginal claim.
Actual public leaf A, private pre-byte state H, observed byte Y.
"""
from collections import Counter
from predictive_state_operations import ticks

class TraceRefinement:
    def __init__(self,tape,bits,work,external_records=0,public_counts=None):
        self.T=tape;self.bits=bits;self.W=work;self.ext=external_records+tape.N+len(tape.P)
        self.C=Counter();self.A=Counter()if public_counts is None else None;self.public_counts=public_counts;self.H=Counter();self.n=0;self.available=True
    def observe(self,leaf,state,byte):
        """Call immediately before actual decoded candidate advances.
        Optional record-cap refusal drops diagnostic only, not source
        likelihood. Work/deadline refusal remains actual shared budget."""
        if not self.available:return
        k=(leaf,state,byte);a=(leaf,byte);extra=int(k not in self.C)+int(state not in self.H)+int(self.A is not None and a not in self.A)
        used=len(self.C)+len(self.H)+(len(self.A)if self.A is not None else 0)
        if self.ext+used+extra>self.W.rc:
            self.available=False;self.C.clear();self.H.clear()
            if self.A is not None:self.A.clear()
            return
        self.W.charge(1,self.ext+used+extra,'fixed_trace_entropy_marks')
        self.C[k]+=1;self.H[state]+=1
        if self.A is not None:self.A[a]+=1
        self.n+=1
    def result(self,actual_fee_lower_bits=0):
        if not self.available:return {'status':'optional diagnostic retention refused'}
        if self.n!=self.T.N:raise ValueError('complete actual fixed-trace replay required')
        A=self.A if self.public_counts is None else self.public_counts
        if sum(A.values())!=self.n:raise ValueError('actual source public counts identity')
        P=Counter();Q=Counter()
        for (l,c),n in A.items():P[l]+=n
        for (l,s,c),n in self.C.items():Q[l,s]+=n
        def ent(H,group):
            lo=hi=0
            from fractions import Fraction as F
            for k,n in H.items():
                self.W.charge(1,kind='fixed_trace_entropy_score');a,b=ticks(F(group(k),n),self.bits);lo+=n*a;hi+=n*b
            return lo,hi
        h=ent(A,lambda k:P[k[0]]);j=ent(self.C,lambda k:Q[k[:2]])
        oldlo=oldhi=0
        for k,n in A.items():
            self.W.charge(1,kind='fixed_trace_base_nll');a,b=ticks(1/self.T.P[k],self.bits);oldlo+=n*a;oldhi+=n*b
        I=(max(0,h[0]-j[1]),max(0,h[1]-j[0]))
        fee=actual_fee_lower_bits*(1<<self.bits)
        return dict(status='actual fixed-source trace, unrestricted empirical conditional rows',bits=self.bits,old_base_nll=(oldlo,oldhi),
                    row_only_empirical_nll=h,state_refined_empirical_nll=j,
                    conditional_information=I,row_only_recalibration_room=(oldlo-h[1],oldhi-h[0]),
                    fixed_trace_raw_gain_upper=oldhi-j[0],fixed_trace_paid_upper=oldhi-j[0]-fee,
                    state_occupancy=dict(self.H),events=self.n)
