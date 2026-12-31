"""Exact source-trained strongest matched PST one-row comparator.

Same frozen FNG, actual source atom counts, K=1 identity action and
no hidden state/guard. Same original row_menu(chain=True) proposal
family/width inputs, compressed exact derivative and likelihood
ratios; actual Model wire/decoded full Tape.score verified winner.
No additional source grammar or arbitrary rate grid.
"""
from collections import Counter,defaultdict
from fractions import Fraction as F
from predictive_state_operations import (Model,Row,Work,Refused,ticks,
    line_neighbors,width_caps_for_row)
from pst_guard_forest_v2 import tail_bytes

class Atoms:
    """Actual source sufficient counts by byte and exact frozen base
    target probability. Multiplicity of equal ratio factors exact."""
    def __init__(self,tape,work,counts=None,external_records=0):
        self.T=tape;self.W=work;self.ext=external_records+tape.N+len(tape.P)
        if counts is None:
            H=Counter()
            for D in tape.docs:
                for k in D:
                    work.charge(1,self.ext+len(H),'pst_row_only_actual_counts');H[k]+=1
        else:
            # Caller must bind counts to same actual immutable source,
            # e.g. lengths of exact per-atom posting arrays.
            H=counts
            if sum(H.values())!=tape.N or any(k not in tape.P or type(n)is not int or n<=0 for k,n in H.items()):raise ValueError('actual bound source atom counts')
        self.by=defaultdict(Counter);self.count=Counter();self.N=0;g=0
        for (l,y),n in H.items():
            work.charge(1,self.ext+len(H)+g,'pst_row_only_group');p=tape.P[l,y];A=self.by[y]
            if p not in A:g+=1
            A[p]+=n;self.count[y]+=n;self.N+=n
        if self.N!=tape.N:raise ValueError('actual source extent')
        self.records=sum(map(len,self.by.values()))+len(self.by)+len(self.count)
        work.charge(0,self.ext+self.records,'pst_row_only_groups')
    def gain(self,old,new,bits):
        A=dict(old.extra);B=dict(new.extra);lo=hi=0;constant=Counter()
        for y,H in self.by.items():
            a=A.get(y,0);b=B.get(y,0)
            if new.base*a==old.base*b:
                q=F(new.base*old.total,old.base*new.total);constant[q]+=self.count[y];continue
            for p,n in H.items():
                self.W.charge(1,kind='pst_row_only_matched_gain')
                q=new.prob(p,y)/old.prob(p,y);l,h=ticks(q,bits);lo+=n*l;hi+=n*h
        for q,n in constant.items():
            self.W.charge(1,kind='pst_row_only_constant_gain');l,h=ticks(q,bits);lo+=n*l;hi+=n*h
        return lo,hi
    def ceiling(self,bits):
        u=0
        for H in self.by.values():
            for p,n in H.items():self.W.charge(1,kind='pst_row_only_ceiling');u+=n*ticks(1/p,bits)[1]
        return u
    def prepare(self,r):
        """Exact compressed vertex directions and derivative rows.
        For extra-byte y, nonmatches aggregate since derivative
        −1/(1−α), independent p/q. For base vertex, ratio p/q
        determines derivative, all equal ratios merged."""
        G=[];A={};Q=defaultdict(int);D=F(0)
        for y,H in self.by.items():
            U=Counter();g=F(0)
            for p,n in H.items():
                self.W.charge(1,kind='pst_row_only_derivative_group');q=r.prob(p,y);U[q]+=n;g+=F(n)/q
                x=p/q;Q[x]+=n;D+=n*x
            if g>self.N:
                G.append((y,g-self.N));v=tuple((y,n,F(1),q)for q,n in U.items());n=self.N-self.count[y]
                if n:v+=(((y+1)%256,n,F(1),F(1)),)
                A[y]=v
        if D>self.N:
            G.append((None,D-self.N));A[None]=tuple((0,n,x,F(1))for x,n in Q.items())
        G.sort(key=lambda z:(-z[1],-1 if z[0]is None else z[0]))
        return tuple(G),A
    def offers(self,start,caps,bits,row_cap,chain=True):
        # Bit-identical original finite proposal menu and chain tie
        # decisions; synthetic derivative-only records never raw score.
        seen={start};yield start;r=start
        while self.N:
            G,A=self.prepare(r)
            if not G:break
            D=width_caps_for_row(r,row_cap,self.W,self.N)if caps is None else iter(caps);best=None
            for cap in D:
                for y,v in G:
                    for a in line_neighbors(A[y],y,cap,self.W):
                        q=r.vertex(y,a)
                        if q in seen or row_cap is not None and len(q.wire())>row_cap:continue
                        self.W.charge(1,kind='pst_row_only_actual_offer');seen.add(q);lo,hi=self.gain(r,q,bits);yield q
                        if lo>0 and(best is None or(lo,-len(q.wire()))>best[:2]):best=(lo,-len(q.wire()),q)
            if best is None or not chain:break
            r=best[2]

def fit_row_only(tape,work,denominator_caps=None,cp_cap=None,progress=None,counts=None,external_records=0):
    """One independently trained no-state source comparator, actual
    portable PST1 Row CP; compare same frozen base, not identity-arm
    of trained stateful model. No source data/test outside caller.
    """
    M=Model(tape.base);cp=M.wire(work);bits=(8*max(1,tape.N)).bit_length()+8;scale=8*(1<<bits);old=Row();best=0;winner=M;tele=Counter();cap=cp_cap;ceil=None
    if cp_cap is not None and cp_cap<len(cp):raise Refused('actual base outside hard cap')
    caps=None if denominator_caps is None else tuple(sorted(set(denominator_caps)))
    if caps is not None and(not caps or any(type(x)is not int or x<1 for x in caps)):raise ValueError('actual denominator widths')
    def verify(v):
        nonlocal best,winner
        if v is None or v[0]<=best:return
        L,H,z,lo,hi,fee=v;N=Model.read(z);a,b=tape.score(M,N,bits,work)
        if(a,b)!=(lo,hi):raise AssertionError('actual grouped row ticks != direct score')
        winner=N;best=L;tele['verified_incumbents']+=1
        if progress:progress(N,dict(scope='independent K1 row-only',raw_lo=a,raw_hi=b,fee=fee,paid_lo=L,bits=bits,_wire=z))
    status='original finite row vertex chain menu; other row representations unresolved';pending=None;upper=0
    try:
        A=Atoms(tape,work,counts,external_records);ceil=A.ceiling(bits)
        cap=len(cp)+max(0,ceil-1)//scale if cp_cap is None else min(cp_cap,len(cp)+max(0,ceil-1)//scale)
        fixed=len(M.prefix(work))+tail_bytes(M)-len(old.wire());row_cap=max(0,cap-fixed)
        for r in A.offers(old,caps,bits,row_cap,True):
            if r==old:continue
            tele['row_offers']+=1;N=M.row(0,r);z=N.wire(work)
            if len(z)>cap:tele['actual_code_cap']+=1;continue
            lo,hi=A.gain(old,r,bits);fee=scale*(len(z)-len(cp));upper=max(upper,hi-fee);v=(lo-fee,hi-fee,z,lo,hi,fee)
            if v[0]>best and(pending is None or v[0]>pending[0]):
                pending=v
                if winner is M:verify(pending);pending=None
        verify(pending)
    except (Refused,MemoryError)as e:status='resource partial: '+str(e)
    return winner,dict(scope='same frozen FNG, independently trained K1 row only; no hidden state',status=status,bits=bits,paid_lower=best,
        raw_ceiling=ceil,cp_cap=cap,finite_offered_residual_upper=None if status.startswith('resource')else max(best,upper),
        work=work.n,peak_named=work.peak,stats=dict(tele),work_by_kind=dict(work.stats))
