"""Exact exposure-span sufficient-sum DP, competing with threshold cut.
Same nominal separable field price/header lower. No claim physical bit
complexity from named state/transition counts."""
from normalized_ticket_lattice import *

def variation(H,M):
    # Upper count of reachable sums of nonnegative integer exposures over
    # arbitrary finite nonuniform integer menus (gcd-lattice interval).
    lo=hi=0;g=0
    for c,a in H:
        v=M[c];lo+=a*v[0];hi+=a*v[-1]
        for x in v[1:]:g=gcd(g,a*(x-v[0]))
    return (hi-lo)//g+1 if g else 1

class SumPlan:
    def __init__(self,P,M):
        self.P=P;self.M=M;self.B=P.B
        keys=tuple(c for c,v in M.items()if len(v)>1);idx={c:i for i,c in enumerate(keys)}
        R=[]
        for ri,(d,H,m,old)in enumerate(P.rows):
            self.B.charge('exposure variation preflight',sum(len(M[c])for c,x in H)+1)
            if any(c in idx and x for c,x in H):R.append((variation(H,M),ri))
        # Minimum product of per-actual-row reachable-sum count bounds
        # among independent bases by weighted linear matroid greedy.
        # log(count) has same order, no numerical logarithm needed.
        piv={};basis=[]
        for n,ri in sorted(R):
            self.B.retain(len(R)+(len(piv)+1)*len(keys))
            v=[F(0)]*len(keys)
            self.B.charge('exposure basis rows',len(keys))
            for c,x in P.rows[ri][1]:
                if c in idx:v[idx[c]]=F(x)
            for j,b in sorted(piv.items()):
                if v[j]:
                    x=v[j];v=[a-x*y for a,y in zip(v,b)]
                    self.B.charge('exposure basis arithmetic',len(v))
            j=next((i for i,x in enumerate(v)if x),None)
            if j is None:continue
            x=v[j];piv[j]=tuple(a/x for a in v);basis.append(ri)
        self.basis=tuple(basis);self.rank=len(basis)
        self.vec={c:tuple(dict(P.rows[ri][1]).get(c,0)for ri in basis)for c in M}
        # Deterministic order minimizing immediate conservative projected
        # transition envelope, not a claimed global optimal order.
        Rem=set(M);order=[];lo=[0]*self.rank;hi=lo[:];G=lo[:];states=1;tuples=1;work=0;peak=1;levels=[]
        def nxt(c):
            A=[];B=[];D=[]
            for a,b,g,x in zip(lo,hi,G,self.vec[c]):
                A.append(a+x*M[c][0]);B.append(b+x*M[c][-1]);D.append(gcd(g,*(x*(v-M[c][0])for v in M[c][1:])))
            count=prod((b-a)//g+1 if g else 1 for a,b,g in zip(A,B,D))
            return min(states*len(M[c]),count),A,B,D
        while Rem:
            self.B.charge('sum-DP preflight order',sum((self.rank+1)*len(M[c])for c in Rem))
            c=min(Rem,key=lambda c:(nxt(c)[0],len(M[c]),c));ns,lo,hi,G=nxt(c)
            Rem.remove(c);order.append(c);work+=states*len(M[c]);tuples*=len(M[c]);peak=max(peak,states+ns);states=ns;levels.append(states)
        self.order=tuple(order);self.upper=work;self.peak=peak;self.final=states;self.levels=tuple(levels)
    def solve(self,mode,callback=None):
        P=self.P;E=self.M;A=P.modes[mode];B=P.B;D={(0,)*self.rank:(Counter(),())};calls=0
        for c in self.order:
            T={};vals=[]
            for v in E[c]:
                z=constant(8*A.tariff(c,v))
                if P.J[c]:atom(z,F(P.current[c],v),P.J[c])
                vals.append((v,z,tuple(x*v for x in self.vec[c])))
            for s,(x,trace)in D.items():
                for v,z,d in vals:
                    B.charge('sufficient sum transitions');k=tuple(a+b for a,b in zip(s,d));q=bag_add(x,z);calls+=1
                    if k not in T or cmp(q,T[k][0],B)<0:T[k]=q,trace+(v,)
                B.retain(len(D)+len(T))
            D=T
        best=None;value=None;n=0
        for k,(z,t)in D.items():
            V=dict(zip(self.order,t))
            # Same basis sums imply every row denominator equal; best
            # modular representative is exact within nominal header box.
            q=bag_add(P.negQ(V,True),constant(8*(A.fixed+A.lower_header(E)+sum(A.tariff(c,v)for c,v in V.items())-P.bytes)))
            if value is None or cmp(q,value,B)<0:best,value=V,q
            n+=1
        if callback:callback(best)
        return best,value,dict(route='sufficient sum DP',direct=0,cuts=0,knots=0,rank=self.rank,states=n,transitions=calls,preflight=self.upper,peak_bound=self.peak)
