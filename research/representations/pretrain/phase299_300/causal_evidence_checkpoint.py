"""Portable complete field-boundary ECI1 continuation.

Reuse actual independently decoded old JIS1 PPM+role state because
BOTH old predictive experts advance on every same observed byte and
STOP, independent of new context/rate/posterior. No retraining or raw
source needed to restore. Exact fixed model, exact rational Bayesian
posterior or explicitly rounded-ticket continuation are distinct
modes. Rounded mode requires separate actual regret certificate.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from math import ceil
from causal_native_package import u,blob,Reader as Code,finish
from causal_evidence_training import Model,FixedModel
from phase202_input_trained_state import encode as old_encode,decode as old_decode
from prequential_group_evidence import prior,Exp2
from predictive_state_operations import ticks
from joint_latent_parse import Refused


def read_model(cp):
    if cp.startswith(b'ECP1'):return Model.read(cp)
    return FixedModel.read(cp)


def old_parts(w):
    R=Code(w)
    if R.raw(4)!=b'JIS1':raise ValueError('actual completed old input state')
    cp=R.blob();n=R.uint();p=R.blob();r=R.blob();finish(R,old_encode(cp,p,r,n));return cp,n,p,r


def qwire(q):return u(q.numerator)+u(q.denominator)


@dataclass(frozen=True)
class Checkpoint:
    cp:bytes
    fields:int
    old_ppm:bytes
    old_role:bytes
    state:int
    mode:int # 0 fixed, 1 exact rational, 2 explicitly rounded tickets
    rows:tuple=()
    def __post_init__(self):
        M=read_model(self.cp);G=M.machine.groups*(2 if M.machine.phase else 1);A=[]
        if type(self.fields)is not int or self.fields<0 or type(self.state)is not int or not 0<=self.state<len(M.machine.group)or type(self.old_ppm)is not bytes or type(self.old_role)is not bytes or self.mode not in(0,1,2):raise ValueError('actual complete causal input continuation')
        if isinstance(M,FixedModel):
            if self.mode or self.rows:raise ValueError('fixed rate continuation has no posterior')
        elif not self.mode:raise ValueError('actual persistent expert continuation mode')
        else:
            I=set();base=tuple(F(t,sum(M.tickets))for t in M.tickets)
            for k,q in self.rows:
                if type(k)is not int or not 0<=k<G or k in I:raise ValueError('actual distinct physical posterior groups')
                I.add(k)
                if self.mode==1:
                    a=tuple(map(F,q))
                    if len(a)!=len(M.rates)or min(a)<0 or a[0]<=0 or sum(a)!=1:raise ValueError('actual exact proper posterior')
                    if a!=base:A.append((k,a))
                else:
                    a=prior(q)
                    if len(a)!=len(M.rates):raise ValueError('actual proper rounded posterior')
                    if tuple(F(t,sum(a))for t in a)!=base:A.append((k,a))
        object.__setattr__(self,'rows',tuple(sorted(A)))
    @classmethod
    def from_old(cls,cp,jis,state,mode=0,rows=(),*,owner_certified=False):
        if owner_certified is not True:raise ValueError('actual same completed chronological source observer state')
        b,n,p,r=old_parts(jis);M=read_model(cp)
        if b!=M.base:raise ValueError('actual same old causal provider checkpoint')
        return cls(cp,n,p,r,state,mode,tuple(rows))
    def wire(self):
        z=b'ECI1'+blob(self.cp)+u(self.fields)+blob(self.old_ppm)+blob(self.old_role)+u(self.state)+bytes((self.mode,))+u(len(self.rows))
        if self.mode==1:return z+b''.join(u(k)+b''.join(qwire(x)for x in A)for k,A in self.rows)
        return z+b''.join(u(k)+b''.join(map(u,A))for k,A in self.rows)
    @classmethod
    def read(cls,w):
        R=Code(w)
        if R.raw(4)!=b'ECI1':raise ValueError('actual trained causal evidence state')
        cp=R.blob();M=read_model(cp);n=R.uint();p=R.blob();r=R.blob();s=R.uint();k=R.raw(1)[0];G=R.uint();E=len(M.rates)
        if k not in(0,1,2):raise ValueError('actual continuation posterior mode')
        A=tuple((R.uint(),tuple(F(R.uint(),R.uint())if k==1 else R.uint()for _ in range(E)))for _ in range(G));X=cls(cp,n,p,r,s,k,A);finish(R,X.wire());return X
    def reader(self,L):
        M=read_model(self.cp);base,n,P,R,T=old_decode(old_encode(M.base,self.old_ppm,self.old_role,self.fields),L)
        if base!=M.base or n!=self.fields:raise ValueError('actual same old completed source state')
        A=dict(committed=R,ppm=P,fields=n,state=self.state)
        if self.mode:
            A['posteriors']=self.rows if self.mode==1 else tuple((g,tuple(F(t,sum(q))for t in q))for g,q in self.rows)
        return M.reader(L,**A)


def winner_rounding(rows,experts,bits,L,D):
    """No new source traversal needed for uniform prior if owner kept
    exact directed per-group best fixed expert log and mixture log.
    p_winner >= 2^(best_LO−mix_HI)/E. All other posterior weights
    <=1−p_winner_lower. Ceil actual D times these uppers, retain
    old reserve. Uniform pointwise future regret certificate.
    rows=(group, winner actual expert ID, best tick-pair, mixture pair).
    """
    if type(experts)is not int or experts<1 or type(D)is not int or D<1:raise ValueError('actual finite uniform prior and posterior ticket scale')
    X=Exp2(bits,(1,)*experts,L);A=[];regret=0;stats=[]
    for k,j,b,m in rows:
        if type(j)is not int or not 0<=j<experts or b[0]>b[1]or m[0]>m[1]:raise ValueError('actual directed owner group witness')
        e,z=X.value(b[0]-m[1],False)
        if e>=0:
            if L.bits is not None and e+z.bit_length()>L.bits:raise Refused('actual winner posterior exponent cap')
            p=min(F(1),F(z<<e,X.Q*experts))
        else:
            # If the exponent is below the existing dyadic mantissa
            # precision, lower zero is a safe no-information bound.
            z=0 if -e>=z.bit_length()else z>>(-e);p=min(F(1),F(z,X.Q*experts))
        q=[ceil(D*(1-p))]*experts;q[j]=D;q[0]=max(1,q[0]);s=sum(q);A.append((k,prior(q)));u=ticks(F(s,D),bits)[1];regret+=u;stats.append((k,p,u))
    return tuple(sorted(A)),regret,tuple(stats)
