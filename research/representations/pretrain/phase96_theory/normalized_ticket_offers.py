"""Exact conditional positive normalized-component ticket optimizer.
No arbitrary integer ticket maximum. Finite root from actual old-posterior
counts, or bounded likelihood asymptote plus physical model price. ULEB
physical plateau contract with finite special (default/omitted) values.
For joint multivalue proposals, conditional candidates are NOT a global
all-integer joint certificate.
"""
from normalized_ticket_lattice import *

class Coordinate:
    def __init__(self,P,c):
        self.P=P;self.c=c;self.old=P.current[c];self.J=P.J[c];self.B=P.B
        T=Counter()
        for d,H,m,v in P.rows:
            a=dict(H).get(c,0)
            if not a:continue
            z=v-a*self.old
            if z<=0:raise ValueError('positive reserve')
            g=gcd(z,a);T[z//g,a//g]+=m
            self.B.charge('coordinate exposure preparation',len(H)+1)
        self.rows=tuple((z,a,m)for(z,a),m in T.items())
        self.N=sum(m for z,a,m in self.rows)
        if self.J>0 and self.old<=0:raise ValueError('positive old ticket mark')
    @property
    def low(self):return int(self.J>0)
    def derivative(self,t):
        # dQ/d(log t), exact sign even at rational t. At t=0
        # use continuous one-sided limit of logarithmic derivative.
        self.B.charge('coordinate derivative',len(self.rows)+1)
        return self.J-sum(m*F(a*t,z+a*t)for z,a,m in self.rows)
    def neg(self,t):
        if t<self.low:raise ValueError('component auxiliary support')
        R=Counter()
        if self.J:atom(R,F(self.old,t),self.J)
        for z,a,m in self.rows:atom(R,F(z+a*t,z+a*self.old),m)
        self.B.charge('coordinate factor',len(self.rows)+1)
        return R
    def root(self):
        if not self.J:return (0,0)
        if self.J>=self.N:return None
        if self.derivative(1)<=0:return(1,1)
        a=1;b=2
        while self.derivative(b)>0:a=b;b*=2
        while b-a>1:
            m=(a+b)//2
            if self.derivative(m)>0:a=m
            else:b=m
        return a,b
    def asymptote(self):
        # If J equals exposure invocation total, finite raw auxiliary
        # gain limit even though no finite unpriced stationary optimum.
        if self.J!=self.N:raise ValueError('no finite monotone asymptote')
        R=Counter()
        if not self.J:return R
        for z,a,m in self.rows:atom(R,F(z+a*self.old,a*self.old),m)
        return R

@dataclass(frozen=True)
class PlateauPrice:
    # Contract: except finite specials, exact actual full price is
    # constant within each ULEB width, and nondecreasing across widths;
    # actual full price >= ordinary fixed_floor + ULEB(ticket) length.
    # Specials may be any values, priced individually.
    price:object
    special:tuple=()
    fixed_floor:int=0
    def __post_init__(self):
        if self.fixed_floor<0 or any(type(x)is not int or x<0 for x in self.special):raise ValueError('physical plateau contract')

def grid_price(X,c):
    from neutral_donor_grid import Grid
    if not 0<=c<X.size:raise ValueError('cell')
    t0=X.default
    def price(t):
        Y=X.replace({c:t});return min(Y.price(0),Y.price(1))
    # Nondefault selected ticket field actual bytes in both modes.
    # Fixed price excluding its ULEB is exact minimum over modes.
    # Use t=0 unless default=0 (NGD1 default≥1).
    floor=min(X.replace({c:0}).price(0),X.replace({c:0}).price(1))-1
    return PlateauPrice(price,(t0,),floor)

def offer(Q,C,byte_cap=None,all_plateaus=False):
    """Exact best conditional paid ticket and all admissible representative
    candidates from physically relevant constant-price plateaus. The
    plateau representatives are jointly useful proposals, but not all
    possible joint optima across simultaneous changes.
    """
    B=Q.B;P=Q.P;S=set(C.special);low=Q.low
    if byte_cap is not None and(type(byte_cap)is not int or byte_cap<0):raise ValueError('physical hard cap')
    best=None;bestcost=None;trials=[];offered=set();seen=set();complete=True
    def trial(t):
        nonlocal best,bestcost
        if t<low or t in seen:return
        seen.add(t);offered.add(t);p=C.price(t)
        B.charge('coordinate physical plateau')
        if type(p)is not int or p<0:raise ValueError('actual code price')
        if byte_cap is not None and p>byte_cap:return
        q=bag_add(Q.neg(t),constant(8*(p-P.bytes)))
        trials.append((t,p,tuple(map(str,enclosure(q)))))
        if bestcost is None or cmp(q,bestcost,B)<0:best,bestcost=t,q
    # Exact feasible anchor: smallest nonspecial (monotone ordinary
    # prices) + every exceptional code point + current.
    first=low
    while first in S:first+=1
    try:
        for t in sorted(S|{Q.old,first}):trial(t)
        if best is None:
            return None,tuple(sorted(offered)),dict(complete=True,reason='no actual feasible ticket')
        root=Q.root()
        if root is not None:
            # No ordinary ticket beyond first ordinary value >=ceil(root)
            # can improve raw or physical tariff. Exceptional far points
            # already evaluated independently, no huge artificial grid.
            U=max(low,root[1])
            while U in S:U+=1
            l,h=root
            # Best possible raw conditional cost, independent of fee.
            rawlower=Q.neg(l)
            if h!=l:
                z=Q.neg(h)
                if cmp(z,rawlower,B)<0:rawlower=z
            # Preserve the integer unpriced root neighbors for JOINT
            # proposals even if their scalar price is screened.
            offered.update(root)
        else:
            # Monotone objective. Proper positive background normally
            # yields J<N; J=N has finite raw gain asymptote. J>N is
            # incompatible with actual posterior counts but can be a
            # supplied abstract objective: require physical cap.
            price_cap=byte_cap
            if Q.J==Q.N:
                sup=Q.asymptote();rawlower=minus(sup);q=bag_add(bestcost,sup)
                # If a candidate beats the actual anchor, its fee cannot
                # exceed current bytes + (anchor negative-cost+raw sup)/8.
                r=enclosure(q,32)[1];u=P.bytes+r//8
                price_cap=u if price_cap is None else min(price_cap,u)
            elif price_cap is None:
                return best,tuple(sorted(offered)),dict(complete=False,reason='nonstationary abstract counts, need physical cap',trials=trials)
            width=price_cap-C.fixed_floor
            if width<1:return best,tuple(sorted(offered)),dict(complete=True,reason='only already checked specials',trials=trials)
            U=(1<<(7*width))-1; l=h=U
            if Q.J!=Q.N:rawlower=Q.neg(U)
        # Optional hard-cap lower truncates ordinary ticket width safely.
        if byte_cap is not None:
            width=byte_cap-C.fixed_floor
            if width<1:U=low-1
            elif U.bit_length()>7*width:U=(1<<(7*width))-1
        # Split actual ULEB width intervals at every special value;
        # ordinary plateaus each have unimodal conditional objective.
        a=low;b=127;scanned=low-1;future=None
        while a<=U:
            z=min(b,U);cuts=sorted({a,z+1}|{t for t in S if a<=t<=z}|{t+1 for t in S if a<=t<=z})
            for x,y in zip(cuts,cuts[1:]):
                if x>=y or x in S:continue
                # The conditional root neighbors are sufficient for the
                # exact univariate optimum. Include both endpoints too
                # as explicit width-derived JOINT proposals (not pruned
                # by individually unprofitable full code).
                V={min(max(l,x),y-1),min(max(h,x),y-1),x,y-1}
                for t in sorted(V):trial(t)
            scanned=z;a=b+1;b=(b+1)*128-1
            B.charge('coordinate physical width')
            # Dynamic future physical-fee certificate substantially
            # avoids enumerating thousands of monotone-asymptotic tiers.
            # Exact scalar optimization only; wider jointly useful
            # tickets not proved excluded from a multi-cell block.
            x=a
            while x in S:x+=1
            if not all_plateaus and x<=U:
                future=bag_add(rawlower,constant(8*(C.price(x)-P.bytes)))
                if cmp(future,bestcost,B)>=0:break

        return best,tuple(sorted(offered)),dict(complete=True,root=root,ordinary_max=U,scanned_max=scanned,future_lower=None if future is None else tuple(map(str,enclosure(future))),trials=trials,best_cost=tuple(map(str,enclosure(bestcost)),),**B.report())
    except(Refuse,MemoryError,RecursionError):
        return best,tuple(sorted(offered)),dict(complete=False,reason='resource refusal',trials=trials,best_cost=None if bestcost is None else tuple(map(str,enclosure(bestcost))),**B.report())

def grid_menus(P,X,marks,cells,byte_cap=None):
    """Conditional offers from actual NGD1 posterior/record widths.
    Do not discard a candidate merely because other current tickets
    consume code: the final joint lattice has its own actual hard cap.
    To cap individual offers use explicit byte_cap (proposal scope)."""
    from neutral_grid_lattice_adapter import problem
    Q=problem(P,X,marks,cells);M={};R={}
    for c in Q.current:
        v,A,s=offer(Coordinate(Q,c),grid_price(X,c),byte_cap)
        M[c]=tuple(sorted(set(A)|{Q.current[c]}));R[c]=s
    return M,R
