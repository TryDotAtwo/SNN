"""Exact fixed-latent-parse posterior head acquisition; no corpus loader.

Posterior rows must come from complete actual joint_latent_parse execution
with the SAME immutable event program and input law. A change to that
program requires new posterior; a readout-only tied edit does not. Weak raw
answer endpoints enter only score/counts, never latent-state inference.
All-head dual is over arbitrary proper answer laws for each actual head
identity, independent of ticket syntax. Physical CP + independent decoded
full source replay belong to caller.
"""
from collections import defaultdict
from fractions import Fraction as F
from predictive_state_operations import ticks,Refused
from raw_typed_answer import AnswerRow

def frac(x):
    if isinstance(x,float)or isinstance(x,bool):raise ValueError('exact rational endpoint')
    return F(x)

def box(P):
    D={}
    for k,x in P.items():
        l,h=map(frac,x)
        if not 0<=l<=h<=1:raise ValueError('actual posterior coordinate')
        if h:D[k]=(l,h)
    if not D or not sum(a for a,b in D.values())<=1<=sum(b for a,b in D.values()):
        raise ValueError('actual complete posterior simplex enclosure')
    return D

def collapse(weights,head):
    """Exact grouped unnormalized parse masses; box normalization.
    weights actual mapping semantic state -> (nonnegative lo,hi).
    head pure actual complete readout identity map incl unknown default.
    """
    D=defaultdict(lambda:[F(0),F(0)])
    l=h=F(0)
    for s,(a,b)in weights.items():
        a,b=frac(a),frac(b)
        if not 0<=a<=b:raise ValueError('positive parse vector')
        if b:
            v=D[head(s)];v[0]+=a;v[1]+=b;l+=a;h+=b
    if l<=0:raise Refused('actual positive input normalization unresolved')
    Q={k:(a/h,min(F(1),b/l))for k,(a,b)in D.items()}
    return box(Q)

def expectation(P,values):
    """Sharp directed extrema over this box AND exact sum1.
    Does not assume independent posterior coordinates."""
    if P.keys()!=values.keys():raise ValueError('actual complete head support')
    Q={k:frac(v)for k,v in values.items()}
    z=sum(P[k][0]*Q[k]for k in P);left=1-sum(a for a,b in P.values())
    def end(reverse):
        q=z;r=left
        for k in sorted(P,key=lambda k:Q[k],reverse=reverse):
            a,b=P[k];d=min(r,b-a);q+=d*Q[k];r-=d
            if not r:break
        if r:raise ValueError('actual feasible posterior box')
        return q
    return end(False),end(True)

def ln2(bits):
    """Exact rational directed atanh series, tail at most one requested
    binary tick. No decimal approximation of log base conversion."""
    if type(bits)is not int or bits<2:raise ValueError('score tick bits')
    t=F(1,3);a=F(0);k=0
    while True:
        a+=2*t/(2*k+1);k+=1;t/=9
        e=2*t/F(2*k+1)/F(8,9)
        if e*(1<<bits)<=1:return a,a+e

def ceil(q):return -((-q.numerator)//q.denominator)

class Panel:
    def __init__(self,rows,answers,bits,W,records,source_token=None):
        self.answers=tuple(answers);self.bits=bits;self.W=W;self.cap=records;self.source_token=source_token
        if not self.answers or tuple(sorted(set(self.answers)))!=self.answers or any(type(y)is not bytes for y in self.answers):raise ValueError('actual answer dictionary')
        if type(bits)is not int or bits<2:raise ValueError('score grid')
        self.rows=[];self.ids=set();self.N=0;self.named=0
        Y=set(self.answers)
        for p,y in rows:
            if y not in Y:raise ValueError('actual observed answer literal')
            P=box(p);n=len(P)+1
            if self.named+n>records:raise Refused('actual posterior panel records')
            W.charge(n,self.named+n,'actual posterior head panel')
            self.rows.append((P,y));self.ids.update(P);self.N+=1;self.named+=n
        self.rows=tuple(self.rows)
        if not self.N:raise ValueError('actual nonempty answer source')
    def charge(self,n,extra=0,kind='actual latent head source arithmetic'):
        if self.named+extra>self.cap:raise Refused('actual posterior panel scratch')
        self.W.charge(n,self.named+extra,kind)
    def probs(self,P,y,heads):
        if not self.ids<=heads.keys():raise ValueError('actual all reachable head rows')
        A={k:heads[k].prob(self.answers,y)for k in P}
        if any(not 0<a<=1 for a in A.values()):raise ValueError('actual positive proper stopped heads')
        self.charge(len(P),len(P),'actual head probability vector')
        return A
    def score(self,heads):
        lo=hi=0
        for P,y in self.rows:
            v=self.probs(P,y,heads);a,b=expectation(P,v)
            if not 0<a<=b<=1:raise Refused('actual positive posterior mixture')
            lo+=ticks(a,self.bits)[0];hi+=ticks(b,self.bits)[1]
        return lo,hi
    def posterior_counts(self,heads):
        """Actual old-program posterior expected answer responsibilities.
        Same input parse posterior, now multiplied by old actual head
        likelihood and normalized by whole answer marginal. Independent
        row-box extrema safe; not a teacher latent assignment."""
        C=defaultdict(lambda:[F(0),F(0)])
        for P,y in self.rows:
            v=self.probs(P,y,heads);q,r=expectation(P,v)
            if q<=0:raise Refused('actual positive old answer law')
            for k,(a,b)in P.items():
                z=C[k,y];z[0]+=a*v[k]/r;z[1]+=min(F(1),b*v[k]/q)
                self.charge(1,3*len(C),'actual all-use posterior expected count')
        return {k:tuple(z)for k,z in C.items()}
    def jensen(self,old,new,counts=None):
        """Raw log2(new/old) lower under fixed actual parse kernel.
        One tied emission row per actual head ID; all its uses summed.
        Directed expectation intervals, strict positive reserve."""
        C=self.posterior_counts(old)if counts is None else counts
        if counts is not None:raise ValueError('use same actual internally bound count panel')
        l=F(0);h=F(0)
        for (k,y),(a,b)in C.items():
            p=new[k].prob(self.answers,y)/old[k].prob(self.answers,y)
            x,z=ticks(p,self.bits)
            l+=a*x if x>=0 else b*x;h+=b*z if z>=0 else a*z
        return l.numerator//l.denominator,ceil(h)
    def proposals(self,old,scale):
        """One source-born positive integer-ticket M step per head.
        Counts midpoint only priority, actual candidate score authority.
        Caller chooses actual scale menu/whole CP tariff (not this helper).
        """
        if type(scale)is not int or scale<1:raise ValueError('actual positive ticket scale')
        C=self.posterior_counts(old);G=defaultdict(dict);I={w:i for i,w in enumerate(self.answers)}
        for (k,y),(a,b)in C.items():G[k][I[y]]=(a+b)/2
        Q=dict(old)
        for k,H in G.items():
            z=sum(H.values())
            if z:Q[k]=AnswerRow(1,tuple(sorted((i,ceil(scale*v/z))for i,v in H.items()if v)))
        return Q
    def all_head_upper(self,heads):
        """Universal raw upper across arbitrary proper complete-string
        readout rows on this fixed actual posterior carrier.
        For any positive u_i, ln(q_i) <= u_i q_i-1-ln(u_i).
        Simplex maximization ties each row across ALL actual occurrences:
        sup L <= sum_k max_y sum_{i:y_i=y}u_i*pi_ik - N - sum_i ln(u_i).
        u_i = 1/midpoint(actual reference q interval), only a dual witness.
        Exact minimum over u_i is attained at reciprocal optimal q_i;
        this call computes one certified outward dual upper.
        """
        G=defaultdict(dict);z=0
        for P,y in self.rows:
            q,r=expectation(P,self.probs(P,y,heads))
            if q<=0:raise Refused('actual positive dual reference')
            u=2/(q+r);z-=ticks(u,self.bits)[0]
            for k,(a,b)in P.items():
                H=G[k];H[y]=H.get(y,F(0))+u*b
                self.charge(1,3*sum(map(len,G.values())),'actual tied all-head dual')
        t=sum(max(H.values())for H in G.values())-self.N;l,h=ln2(self.bits)
        z+=ceil(t*(1<<self.bits)/(l if t>=0 else h))
        return min(0,z)

