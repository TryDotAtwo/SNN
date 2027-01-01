"""Centered neutral latent predictive operations over strongest ECF1.

Source-only. For each actually observed event, old proper rate a_t is
chosen BEFORE the event by decoded strongest FixedModel. Relative
emission under latent sign s=± is 1+epsilon*s*u_t, with
u_t=min(a_t,1-a_t)(R_t-1)/(1-a_t+a_t R_t) in [-1,1].
At boundary a_t=0 this centered direction is absent (not extrapolated).

Fair neutral sign, tied post-event symmetric transition correlation
beta_op, actual observed causal operation identities; STOP reset
explicit. Detached independent signs EXACT strong ECF1 law, not an
approximate equal-rate control. A deterministic filtered mean is
mathematically the same observable law as this hidden process.

Exact all-use second coefficient C=sum_{i<j}u_i*u_j*prod beta.
A finite global remainder bound and positive directed filter scoring
retain actual causal occurrence dependencies; neither raw covariance
nor a numeric proposal alone certifies paid improvement.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from array import array
from collections import Counter
from math import floor,ceil
from latent_rule_provenance import Arena
from joint_latent_parse import Refused
from predictive_state_operations import ticks,ln2_ticks
from causal_evidence_training import FixedModel,_pair
from prequential_group_evidence import REFUSALS


def prod(A,B):
    z=[a*b for a in A for b in B];return min(z),max(z)

def scale(A,b):
    b=F(b);z=[b*x for x in A];return floor(min(z)),ceil(max(z))

def add(A,B):return A[0]+B[0],A[1]+B[1]

def absmax(A):return max(map(abs,A))

def definite_sign(A):return 1 if A[0]>0 else -1 if A[1]<0 else 0

def _put(A,z):
    if isinstance(A,array)and any(not -(1<<63)<=x<1<<63 for x in z):A=list(A)
    A.extend(z);return A


@dataclass(frozen=True)
class Dispatch:
    """Actual self-shared transition operation identity: either one
    latent operation or decoded old public transition-map identity.
    No target-before-emission routing. Reset at observed STOP is
    declared physical control (same known field boundary).
    """
    mode:int=1
    reset:bool=True
    def __post_init__(self):
        if self.mode not in(0,1)or type(self.reset)is not bool:raise ValueError('actual latent typed transition dispatch')
    def keys(self,M):
        if self.mode==0:return ((),)
        return tuple(dict.fromkeys(M.machine.maps))
    def op(self,M,t,stop):
        if stop and self.reset:return -1
        return 0 if self.mode==0 else self.keys(M).index(M.machine.maps[t+3*int(stop)])


class Tape:
    """Actual owner RoleSource P and independently accepted strong
    ECF1/ECB1 cp. Retain bounded signed evidence boxes and actual
    causal post-event operation source IDs, no raw bytes/targets.
    """
    def __init__(self,P,strong,dispatch=Dispatch()):
        M=FixedModel.read(strong)
        if M.base!=P.base or M.machine.uses_tag and (not P.tag_certified or M.machine.k!=P.k):raise ValueError('actual same complete strongest causal evidence source')
        self.P=P;self.M=M;self.cp=bytes(strong);self.dispatch=dispatch;self.bits=P.bits;self.S=P.S;self.L=P.L;self.W=P.W;self.N=P.N;self.K=len(dispatch.keys(M));self.A=Arena(P.L);self.U=array('q');self.ops=array('i');self.adj=[[0,0]for _ in range(self.K)];self.A1=0;self.A2=0;self.active=0;self.resets=0
        try:
            self.A.add(3*self.N+3*self.K);prev=None;op=-1
            for i,k in enumerate(P.groups(M.machine)):
                a=M.rates[M.assignment[k]];b=min(a,1-a);r,t=_pair(P.rli,i,P.L)
                z=(b*(r-1)/(1-a+a*r),b*(t-1)/(1-a+a*t))
                if not -1<=z[0]<=z[1]<=1:raise AssertionError('actual centered proper rate direction')
                q=(max(-self.S,floor(z[0]*self.S)),min(self.S,ceil(z[1]*self.S)));self.W.charge(1,kind='actual strongest ECF1 centered source evidence');self.U=_put(self.U,q);x=absmax(q);self.A1+=x;self.A2+=x*x;self.active+=int(bool(x))
                if prev is not None and op>=0:
                    l,h=prod(prev,q);self.adj[op][0]+=l;self.adj[op][1]+=h
                t=dispatch.op(M,P.tags[i],bool(P.stop[i]));self.ops.append(t);self.resets+=int(t<0);prev=q;op=t
        except BaseException:self.close();raise
    def close(self):self.U=[];self.ops=[];self.A.close()
    def __enter__(self):return self
    def __exit__(self,*_):self.close()
    def evidence(self,i):return self.U[2*i],self.U[2*i+1]
    def check_beta(self,beta):
        B=tuple(map(F,beta))
        if len(B)!=self.K or any(abs(b)>1 for b in B):raise ValueError('actual symmetric proper transition tickets')
        return B
    def coefficient(self,beta):
        """Directed exact all-use pair Taylor coefficient (S² ticks).
        v_t=sum_{i<t}u_i prod beta; each tied occurrence included.
        """
        B=self.check_beta(beta);v=(0,0);C=(0,0);S=self.S
        for i,k in enumerate(self.ops):
            self.W.charge(1,kind='actual centered latent covariance recurrence');q=self.evidence(i);C=add(C,prod(v,q));v=(0,0)if k<0 else scale(add(v,q),B[k])
            if self.L.bits is not None and max(map(lambda x:abs(x).bit_length(),(*C,*v)))>self.L.bits:raise Refused('actual covariance directed integer limb extent')
        return C
    def adjacent(self):
        """Actual derivative at all beta=0, one physical op at a
        time; complete directed signed source, not a fitted direction."""
        return tuple(map(tuple,self.adj))
    def certified_direction(self):
        """Global b from actual certified first-order adjacency A:
        C>=b A - N*b²/(1-b), since |u|<=1.
        Choose least integer reciprocal amplitude <= A/(2N+A).
        A physical rate proposal, not global optimum or exclusion.
        """
        S2=self.S*self.S;sg=tuple(definite_sign(a)for a in self.adj);A=sum((a[0]if s>0 else -a[1]if s<0 else 0)for a,s in zip(self.adj,sg));x=F(A,S2)
        if x<=0:return None
        bound=x/(2*self.N+x);d=ceil(1/bound);b=F(1,d);B=tuple(s*b for s in sg);C=self.coefficient(B)
        return dict(beta=B,adjacent_lower=x,amplitude_upper=bound,coefficient=C,analytic_lower=b*x-self.N*b*b/(1-b))
    def curvature_remainder(self,beta):
        """For max |beta|=b<1, epsilon<=1/2, filter log odds
        contraction gives |m_t|<=min(b,c epsilon), c=(4/3)b/(1-b).
        |m-epsilon*v|<=K1 epsilon³; log remainder <=
        epsilon⁴[K1 sum|u| + K2 sum u²] using same actual source.
        """
        B=self.check_beta(beta);b=max(map(abs,B),default=F(0))
        if b>=1:raise Refused('strict positive mixing required for uniform fourth-order remainder')
        c=F(4,3)*b/(1-b);r=1-b/2
        k1=b*c*(c+1)/((1-b)*r);k2=c*c/(2*r)
        return k1*F(self.A1,self.S)+k2*F(self.A2,self.S*self.S)
    def amplitude(self,beta,C=None):
        """Choose epsilon from the actual certified lower
        L(eps)=C_lo eps²-K eps⁴, no arbitrary epsilon or prior.
        Nearest conservative dyadic 1/d below sqrt(argmax eps²).
        <1/2 strict reserve, charge actual model separately.
        """
        B=self.check_beta(beta);C=self.coefficient(B)if C is None else C;c=F(C[0],self.S*self.S);K=self.curvature_remainder(B)
        if c<=0:return None
        v=min(F(1,4),c/(2*K))if K else F(1,4);d=2
        while F(1,d*d)>v:
            self.W.charge(1,kind='actual certified finite coupling amplitude');d*=2
            if self.L.bits is not None and d.bit_length()>self.L.bits:raise Refused('actual finite coupling ticket limb bound')
        a=F(1,d);l=c*a*a-K*a**4;h=F(C[1],self.S*self.S)*a*a+K*a**4
        lnlo,lnhi=ln2_ticks(self.bits)
        L=floor(l*self.S*self.S/(lnhi if l>=0 else lnlo));H=ceil(h*self.S*self.S/(lnlo if h>=0 else lnhi))
        return dict(epsilon=a,raw=(L,H),coefficient=C,remainder=K,scope='finite centered uniform mixing certificate, no full code')
    def score(self,beta,epsilon):
        """Complete positive observable-source likelihood ratio,
        exact directed finite mean filter. u_t boxes and posterior
        mean grid directed, monotone rational Mobius corners.
        General higher-state positive kernel fallback separate.
        """
        B=self.check_beta(beta);a=F(epsilon);S=self.S
        if not 0<=a<1:raise ValueError('actual strict centered PPM reserve amplitude')
        m=(0,0);lo=hi=0;maxwidth=0
        for i,k in enumerate(self.ops):
            self.W.charge(1,kind='actual directed centered hidden-state filter');u=self.evidence(i);x=prod(m,u);p=1+a*F(x[0],S*S);q=1+a*F(x[1],S*S);lo+=ticks(p,self.bits)[0];hi+=ticks(q,self.bits)[1]
            if k<0:m=(0,0)
            else:
                # h(m,z)=(m+z)/(1+m z) increases in each for
                # |m|<=1, |z|<1, so exact box corners suffice.
                M=tuple(F(x,S)for x in m);Z=tuple(a*F(x,S)for x in u);A=tuple((x+y)/(1+x*y)for x,y in zip(M,Z));m=scale(tuple(x*S for x in A),B[k]);m=max(-S,m[0]),min(S,m[1])
                if m[0]>m[1]:raise AssertionError('actual nonempty directed posterior mean enclosure')
            maxwidth=max(maxwidth,m[1]-m[0])
        return dict(raw=(lo,hi),events=self.N,complete=True,max_mean_width=maxwidth,bits=self.bits)

    def report(self):
        A=self.certified_direction()
        return dict(events=self.N,active=self.active,resets=self.resets,operations=self.K,adjacent=self.adjacent(),scale=self.S*self.S,abs_sum=(self.A1,self.S),square_sum=(self.A2,self.S*self.S),direction=A,amplitude=None if A is None else self.amplitude(A['beta'],A['coefficient']))
