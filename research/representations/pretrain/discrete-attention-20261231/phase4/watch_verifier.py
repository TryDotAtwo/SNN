"""Watch only the guessed terminal read addresses. Exact language equivalence
for this restricted exogenous equality-register + bounded-query memory interface.
Runner: 1 atom input at a time, empty initial banks, atoms ints; None = absent.
Pure callbacks must be equality-equivariant and use no untracked memory.
"""
from collections import deque
from itertools import chain
class NotWatched(Exception):pass
def patterns(n,pinned=0,suffix=()):
    """Restricted-growth equality types, fixing the first pinned atom constants."""
    if not n:yield suffix;return
    k=max((pinned-1,*suffix))+1
    for i in range(k+1):yield from patterns(n-1,pinned,suffix+(i,))
def verify(A,B,cap=None,pinned=0):
    M=[A,B];sizes=[p.arity*p.probes for p in M];tot=0;sketch=0
    for pv in patterns(sum(sizes),pinned):
        s=max((pinned-1,*pv))+1;wat=[];q=0
        for p in M:
            w=[]
            for _ in range(p.probes):w.append(tuple(pv[q:q+p.arity]));q+=p.arity
            wat.append(tuple(dict.fromkeys(w)))
        def freshpair(p,i):return (p.initial_control,tuple(p.initial_registers),tuple(None for _ in wat[i]))
        ini=tuple(freshpair(p,i) for i,p in enumerate(M))
        def norm(st):
            ren={i:i for i in range(s)}
            def v(t):
                if t is None:return None
                if not isinstance(t,int):raise TypeError("this runner handles atom/None registers only")
                if t not in ren:ren[t]=len(ren)
                return ren[t]
            return tuple((ctrl,tuple(map(v,reg)),tuple(map(v,watvals))) for ctrl,reg,watvals in st)
        def check(st):
            ans=[]
            for i,p in enumerate(M):
                c,r,v=st[i]
                def read(k):
                    if k not in wat[i]:raise NotWatched()
                    return v[wat[i].index(k)]
                try:res=p.query(c,r,read)
                except NotWatched:return False
                ans.append(res)
            return ans[0]!=ans[1]
        def step(st,x):
            nxt=[]
            for i,p in enumerate(M):
                ctrl,reg,pay=st[i];ctrl,reg,updates=p.advance(ctrl,reg,x);vs=list(pay)
                for k,v in updates:
                    if k in wat[i]:vs[wat[i].index(k)]=v
                nxt.append((ctrl,reg,tuple(vs)))
            return tuple(nxt)
        start=norm(ini);parents={start:None};agenda=deque([ini]);sketch+=1
        while agenda:
            st=agenda.popleft();idx=norm(st);tot+=1
            if cap is not None and tot>cap:return dict(result='UNKNOWN',sketches=sketch,states=tot-1)
            if check(st):
                seq=[]
                while parents[idx] is not None:
                    idx,x=parents[idx];seq.append(x)
                return dict(result='DIFFERENT',witness=list(reversed(seq)),sketches=sketch,states=tot)
            used=set(range(s))
            for _,r,vals in st:used.update(v for v in chain(r,vals) if v is not None)
            fresh=s
            while fresh in used:fresh+=1
            for x in sorted(used|{fresh}):
                v=step(st,x);j=norm(v)
                if j not in parents:parents[j]=(idx,x);agenda.append(v)
    return dict(result='EQUIVALENT',sketches=sketch,states=tot)

class RawWindow:
    """Executable restricted actual h/g source semantics; tests use no native tags."""
    def __init__(self,head):
        self.w=head['op']['writes'];self.rd=head['op']['read'];self.arity=2
        def width(x):
            if x[0]=='h':
                if not isinstance(x[1],int) or x[1]<0:raise ValueError('invalid register')
                return 1+x[1]
            if x[0]!='g':raise ValueError('unsupported native construct')
            return max(width(x[1]),width(x[2]))
        def reads(x):return 0 if x[0]=='h' else 1+reads(x[1])+reads(x[2])
        if any(x[0]!='h' for w in self.w for x in w):raise ValueError('write may not read bank')
        self.n=max([width(self.rd)]+[width(x) for w in self.w for x in w]);self.probes=reads(self.rd)
        self.initial_control=0;self.initial_registers=(None,)*self.n
    def advance(self,c,r,x):
        r=(x,)+r[:self.n-1];ws=[]
        for a,b,d in self.w:
            src,rel,val=(r[k[1]] for k in (a,b,d))
            if None not in (src,rel,val):ws.append(((rel,src),val))
        return c,r,ws
    def query(self,c,r,f):
        def ev(x):
            if x[0]=='h':return r[x[1]]
            rel=ev(x[1]);src=ev(x[2])
            return None if rel is None or src is None else f((rel,src))
        return ev(self.rd)

class DelayedNext:
    """At n, most recent successor after equal past item j with j<=n-2.
    2 registers suffice for computing delayed writes; later lookup uses latest atom.
    """
    arity=1;probes=1;initial_registers=(None,None);initial_control=0
    def advance(self,c,r,x):
        most,older=r
        return c,(x,most), [] if older is None else [((older,),most)]
    def query(self,c,r,f):return None if r[0] is None else f((r[0],))
class PreviousIf:
    arity=0;probes=0;initial_control=0;initial_registers=(None,None)
    def __init__(self,threshold):self.threshold=threshold
    def advance(self,n,r,x):return min(self.threshold,n+1),(x,r[0]),[]
    def query(self,n,r,f):return None if n<self.threshold else r[1]
