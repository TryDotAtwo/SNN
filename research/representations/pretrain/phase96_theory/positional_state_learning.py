"""Joint raw causal positional dynamics + arbitrary positive donor state
kernel in physical PSK1 code. Shared trace quotient, no latent state labels
supplied. Exact finite offered tickets and code-cap sparse/dense search.
General partial raw Bellman index supplied by architecture lane separately.
"""
from positional_state_library import *
from donor_key_structure import *
from itertools import combinations,product

@dataclass(frozen=True)
class StateModel:
    old:Model; library:Library; s:int=1; changes:tuple=()
    # sparse sorted ((query_state,donor_state,ticket != s-1),...)
    def __post_init__(self):
        n=self.library.n
        if type(self.s)is not int or self.s<1 or self.changes!=tuple(sorted(set(self.changes)))or len({(q,k)for q,k,t in self.changes})!=len(self.changes)or any(type(q)is not int or type(k)is not int or type(t)is not int or not(0<=q<n and 0<=k<n)or t<0 or t==self.default for q,k,t in self.changes):raise ValueError('state key model')
    @property
    def n(self):return self.library.n
    @property
    def default(self):return self.s-1
    @property
    def g(self):return self.old.g
    @property
    def K(self):return self.old.K
    @property
    def base(self):return self.old.base
    def prefix(self):return b'PSK1'+field(self.old.wire())+field(self.library.wire())+put(self.s)
    def sparse_price(self):
        k=len(self.changes);return len(self.prefix())+1+ul(k)+(2*wbits(self.n)*k+7)//8+sum(ul(t)for q,d,t in self.changes)
    def dense_price(self):return len(self.prefix())+1+self.n*self.n*ul(self.default)+sum(ul(t)-ul(self.default)for q,d,t in self.changes)
    def wire(self):
        z=self.prefix();n=self.n;w=wbits(n)
        if self.sparse_price()<=self.dense_price():
            q=self.changes
            z+=b'\0'+put(len(q))+pack(tuple(a for x,y,t in q for a in(x,y)),w)+b''.join(put(t)for x,y,t in q)
        else:
            C={(q,k):t for q,k,t in self.changes}
            z+=b'\1'+b''.join(put(C.get((q,k),self.default))for q in range(n)for k in range(n))
        assert len(z)==min(self.sparse_price(),self.dense_price())
        return z
    @classmethod
    def read(cls,z,old):
        if z[:4]!=b'PSK1':raise ValueError('magic')
        b,p=readfield(z,4)
        if b!=old.wire():raise ValueError('old model mismatch')
        b,p=readfield(z,p);L=Library.read(b);s,p=get(z,p);n=L.n;w=wbits(n)
        if p>=len(z):raise ValueError('state matrix extent')
        tag=z[p];p+=1;C=[]
        if tag==0:
            k,p=get(z,p)
            if k>n*n or k>len(z)-p:raise ValueError('sparse matrix extent')
            a,p=unpack(z,p,2*k,w)
            for q,r in zip(a[::2],a[1::2]):v,p=get(z,p);C.append((q,r,v))
        elif tag==1:
            if n*n>len(z)-p:raise ValueError('dense matrix extent')
            for q in range(n):
                for r in range(n):
                    t,p=get(z,p)
                    if t!=s-1:C.append((q,r,t))
        else:raise ValueError('matrix mode')
        X=cls(old,L,s,tuple(C))
        if p!=len(z)or X.wire()!=z:raise ValueError('canonical state key model')
        return X
    def ticket(self,q,k):return {(a,b):t for a,b,t in self.changes}.get((q,k),self.default)
    def weight(self,w,i,p):
        a=self.library.state(w[:i]);b=self.library.state(w[:p]);return 1+self.s*(self.old.weight(w,i,p)-1)+self.ticket(a,b)
    def key_weights(self):
        # If old has no heads, this is directly PKY1 native state matrix.
        if self.old.heads:raise ValueError('additional old kernel retained')
        return tuple(tuple(1+self.ticket(a,b)for b in range(self.n))for a in range(self.n))

class StateLedger:
    """Reuse sparse causal occurrence denominators + matched endpoint
    groups with actual proposed recurrent state trace as profile.
    No observed state labels/causal query boundaries."""
    def __init__(self,L,T,trace,library):
        self.L=L;self.T=T;self.trace=trace;self.library=library;self.B=L.B;self.D=[]
        for a,c,b in T.edges:
            if library.delta(c)[trace.states[a]]!=trace.states[b]:raise ValueError('library does not realize trace')
        ret=0
        for j,(w,m,path)in enumerate(zip(L.docs,L.weights,T.paths)):
            pr=tuple(trace.states[i]for i in path[:-1]);D=Document(j,w,m,L.old,pr,ret,L.base,self.B,event_base=lambda d,i,y:1/L.D[d].inv[i])
            self.D.append(D);ret+=D.matches
        self.B.retain(ret)
    def raw(self,M):
        if M.library!=self.library or M.old!=self.L.old:raise ValueError('different state structure')
        C={(q,k):t-M.default for q,k,t in M.changes};Q=defaultdict(list)
        for(q,k),v in C.items():Q[q].append((k,v))
        R=Counter()
        for D in self.D:
            V=[F(0)]*(D.n+1);V[-1]=F(1);g=M.g
            for i in reversed(range(D.n)):
                self.B.charge('state raw rows',1+len(D.rows[i])+len(Q.get(D.pr[i],())))
                if not i:V[i]=V[i+1];continue
                q=D.pr[i];d=M.s*D.den[i]+sum(v*D.moments(i,1<<k)for k,v in Q.get(q,()))
                if d<=0:raise ArithmeticError('positive reserve')
                x=F(0)
                for a,p,w,j,v in D.rows[i]:
                    z=M.s*w+C.get((q,p),0);assert z>=1
                    x+=z*v*V[j]
                V[i]=(1-g)*V[i+1]+g*x/d
            atom(R,V[0],D.weight)
        return R

def matrices(old,lib,s,tickets,cap,B):
    """Finite explicit ticket menu, actual sparse/dense wire admission,
    no Cartesian dense search if even its minimum physical bytes fail."""
    values=tuple(sorted(set(tickets)));n=lib.n;default=s-1
    if not values or any(type(v)is not int or v<0 for v in values):raise ValueError('ticket domain')
    X=StateModel(old,lib,s);p=len(X.prefix());w=wbits(n);B.retain(n*n);C=[(a,b)for a in range(n)for b in range(n)]
    other=tuple(t for t in values if t!=default);N=n*n;seen=set()
    if other:
        charge=min(ul(v)for v in other);k0=0 if default in values else N
        for k in range(k0,N+1):
            fee0=p+1+ul(k)+(2*w*k+7)//8+k*charge
            if fee0>cap:break
            if not k:
                yield X;seen.add(());continue
            for ids in combinations(C,k):
                B.charge('matrix sparse support')
                for t in product(other,repeat=k):
                    B.charge('matrix sparse offers')
                    A=tuple((a,b,x)for(a,b),x in zip(ids,t));Y=StateModel(old,lib,s,A)
                    if Y.sparse_price()>cap:continue
                    seen.add(A);B.retain(len(seen));yield Y
    elif default in values and X.sparse_price()<=cap:
        yield X;seen.add(())
    if p+1+N*min(ul(t)for t in values)<=cap:
        for T in product(values,repeat=N):
            B.charge('matrix dense offers')
            A=tuple((a,b,t)for(a,b),t in zip(C,T)if t!=default)
            if A in seen:continue
            Y=StateModel(old,lib,s,A)
            if Y.dense_price()<=cap:yield Y

def effective_min_fee(old):
    # For a strictly uniform old donor kernel, constant state weights
    # cannot affect law. Any effective PSK1 law needs >=2 reached states
    # and nonuniform W, library >=9B + matrix >=4B + actual framing.
    if old.heads:return None
    return 4+len(field(old.wire()))+ul(9)+9+1+4

def fit(L,byte_cap=None,tickets=(0,1,2),scales=(1,),max_states=None,equalities=(),inequalities=(),B=None):
    """Joint exact finite offered state/ticket search; no given arity or
    state trace. Stops at a genuine global empirical+code certificate
    where applicable. Otherwise resource refusal is unresolved."""
    tickets=tuple(tickets);scales=tuple(scales);equalities=tuple(equalities);inequalities=tuple(inequalities)
    B=B or L.B
    if B is not L.B:raise ValueError('same budget')
    old=L.old;T=Trie(L.docs,B);cap=L.cap(byte_cap);best=old;paid=L.oldpaid
    if cap<len(old.wire()):raise ValueError('cap excludes OFF')
    # Every reached state except root needs a first nonidentity incoming
    # transition with explicit destination ID field in declared packed
    # operation codec. Width*(m-1) <= actual checkpoint bits. Restrict
    # FIT-unused states removable with code no larger (report proof).
    a,b=1,T.n+1
    while b-a>1:
        q=(a+b)//2
        if(q-1)*wbits(q)<=8*cap:a=q
        else:b=q
    bound=a
    if max_states is not None:bound=min(bound,max_states)
    O=L.oracle();minfee=effective_min_fee(old);cert=None
    trace_count=groups=rawtests=revtraces=0;complete=True;m=1;incomplete_lib=0
    try:
        for m in range(1,bound+1):
            for A in traces(T,False,m,equalities,inequalities,B,exact_states=m):
                trace_count+=1
                # All deterministic trace partitions enumerated once.
                # Reversible feasibility checked exactly by partial injectivity.
                L0,meta=min_library(A,B);groups+=meta['groups'];incomplete_lib+=int(not meta['complete'])
                rev=all(len({b for a,b in R})==len(R)for c,R in A.partial)
                C=[L0]
                if rev:
                    revtraces+=1
                    R=Trace(A.states,A.partial,A.n,True)
                    L1,meta=min_library(R,B);groups+=meta['groups'];incomplete_lib+=int(not meta['complete'])
                    if len(L1.wire())<=len(L0.wire())and L1.wire()!=L0.wire():C=[L1]+([L0]if len(L1.wire())<len(L0.wire())else [])
                    # If reversible wire dearer, it cannot improve paid
                    # raw objective at this same FIT trace; deployment
                    # alternative retained in separate library solver.
                for lib in C:
                    D=StateLedger(L,T,A,lib)
                    for s in scales:
                        if type(s)is not int or s<1:raise ValueError('positive scale menu')
                        for X in matrices(old,lib,s,tickets,cap,B):
                            Y=StateModel.read(X.wire(),old)
                            R=D.raw(Y);rawtests+=1;v=fee(R,len(Y.wire()))
                            if cmp(v,paid,B)>0:best,paid=Y,v
                            if minfee is not None and len(Y.wire())==minfee and cmp(R,O,B)==0 and cmp(v,L.oldpaid,B)>0:
                                cert='global saturated raw oracle at minimum effective physical PSK1 fee';break
                        if cert:break
                    if cert:break
                if cert:break
            if cert:break
    except(Refuse,RecursionError,MemoryError):complete=False
    # Any incomplete per-trace library fit leaves cost uncertainty unless
    # the population oracle and absolute min effective fee certify.
    if incomplete_lib and not cert:complete=False
    upper=fee(O,minfee if minfee is not None else len(old.wire()))
    if cmp(upper,L.oldpaid)>0:U=enclosure(upper)[1]
    else:U=enclosure(L.oldpaid)[1]
    if cert or complete:U=enclosure(paid)[1]
    return best,dict(complete=complete or bool(cert),global_population_certificate=cert,offered_complete=complete and not cert,visited_state_bound=m,actual_state_bound=bound,declared_state_cap=max_states,ticket_menu=tuple(tickets),scale_menu=tuple(scales),has_constraints=bool(equalities or inequalities),trie_nodes=T.n,traces=trace_count,reversible_traces=revtraces,operation_groups=groups,incomplete_libraries=incomplete_lib,raw_profiles=rawtests,cap=cap,minimum_effective_fee=minfee,paid_gain=tuple(map(str,enclosure(bag_add(paid,minus(L.oldpaid))))),upper_paid_bits=str(U),**B.report())
