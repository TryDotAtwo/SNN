"""Exact sparse causal counterfactual credit for arbitrary deterministic
parameter-addressed, overwrite-memory recurrent programs. All mutable
controller registers are cells too. Actual learned addresses can change."""
from fractions import Fraction as F
from collections import defaultdict,Counter
from dataclasses import dataclass
from bisect import bisect_left
from heapq import heappush,heappop
from time import perf_counter
ABSENT=object()

class Env:
    """Only observable deterministic store/parameter API; immutable values."""
    def __init__(self,params,initial,trace=False):
        self.params={k:v for k,v in params.items()if v is not ABSENT};self.store={k:v for k,v in dict(initial).items()if v is not ABSENT};self.trace=trace;self.first={};self.writes={};self.uses=set()
        self.nread=0;self.nwrite=0;self.nparam=0;self.peak=len(self.store)
    def reset_event(self):
        if self.trace:self.first={};self.writes={};self.uses=set()
    def parameter(self,k,default=ABSENT):
        self.nparam+=1
        if self.trace:self.uses.add(k)
        return self.params.get(k,default)
    def read(self,k,default=ABSENT):
        self.nread+=1
        if self.trace:self.first.setdefault(k,'R')
        return self.store.get(k,default)
    def write(self,k,v):
        self.nwrite+=1
        if self.trace:self.first.setdefault(k,'W');self.writes[k]=v
        if v is ABSENT:self.store.pop(k,None)
        else:self.store[k]=v;self.peak=max(self.peak,len(self.store))
    def delete(self,k):self.write(k,ABSENT)

def step(P,E,ctx,x):
    """Prediction is computed without target x. Only scoring/observed update
    receive x. Context is declared causally available external data."""
    q,aux=P.predict(E,ctx)
    v=F(q.mass(x));assert 0<v<=1 # declared positive proper raw law
    P.observe(E,ctx,x,aux)
    return v

@dataclass
class Event:
    factor:F
    writes:dict

class Trace:
    def __init__(self,program,tape,params,initial=()):
        self.P=program;self.tape=tuple(tape);self.params={k:v for k,v in params.items()if v is not ABSENT};self.initial={k:v for k,v in dict(initial).items()if v is not ABSENT};self.events=[]
        self.access=defaultdict(list);self.versions=defaultdict(list);self.uses=defaultdict(list)
        E=Env(self.params,self.initial,True);C=Counter()
        for t,(ctx,x)in enumerate(self.tape):
            E.reset_event();v=step(program,E,ctx,x);C[v]+=1
            e=Event(v,dict(E.writes));self.events.append(e)
            for k,z in E.first.items():self.access[k].append((t,z))
            for k,w in e.writes.items():self.versions[k].append((t,w))
            for k in E.uses:self.uses[k].append(t)
        self.final=dict(E.store);self.factors=C
        self.stats=dict(events=len(self.tape),reads=E.nread,writes=E.nwrite,param_reads=E.nparam,
                        effective_access_records=sum(map(len,self.access.values())),
                        version_records=sum(map(len,self.versions.values())),
                        param_use_records=sum(map(len,self.uses.values())),
                        final_keys=len(self.final),peak_live_keys=E.peak)
    def before(self,k,t):
        a=self.versions.get(k,())
        j=bisect_left(a,(t,))-1
        return a[j][1]if j>=0 else self.initial.get(k,ABSENT)
    def next_access(self,k,t):
        a=self.access.get(k,());i=bisect_left(a,(t,))
        return a[i]if i<len(a)else None
    def normalized_edit(self,e):
        return {k:v for k,v in e.items()if self.params.get(k,ABSENT)!=v}
    def candidate_params(self,e):
        D=dict(self.params)
        for k,v in e.items():
            if v is ABSENT:D.pop(k,None)
            else:D[k]=v
        return D

class Plain(Trace):
    """Strong full-replay baseline: factor tape only, NO dependency index."""
    def __init__(self,program,tape,params,initial=()):
        self.P=program;self.tape=tuple(tape);self.params={k:v for k,v in params.items()if v is not ABSENT}
        self.initial={k:v for k,v in dict(initial).items()if v is not ABSENT};self.events=[]
        E=Env(self.params,self.initial,False)
        for ctx,x in self.tape:self.events.append(Event(step(program,E,ctx,x),{}))
        self.final=dict(E.store)
        self.stats=dict(events=len(self.tape),reads=E.nread,writes=E.nwrite,param_reads=E.nparam,peak_live_keys=E.peak)


def add_delta(C,old,new):
    if old!=new:
        C[old]-=1;C[new]+=1
        if not C[old]:del C[old]
        if not C[new]:del C[new]
def ratio(C):
    z=F(1)
    for p,n in C.items():
        if n:z*=p**n
    return z

class Overlay:
    """Candidate event-local writes over sparse differences over exact
    baseline version at BEFORE event t; reads may be completely new."""
    def __init__(self,B,t,diff,edit,stats):
        self.B=B;self.t=t;self.diff=diff;self.edit=edit;self.local={};self.stats=stats
    def parameter(self,k,default=ABSENT):
        self.stats['param_reads']+=1
        v=self.edit.get(k,self.B.params.get(k,ABSENT))
        return default if v is ABSENT else v
    def _prior(self,k):
        if k in self.diff:return self.diff[k]
        self.stats['version_queries']+=1
        return self.B.before(k,self.t)
    def read(self,k,default=ABSENT):
        self.stats['reads']+=1
        v=self.local[k]if k in self.local else self._prior(k)
        return default if v is ABSENT else v
    def write(self,k,v):self.stats['writes']+=1;self.local[k]=v
    def delete(self,k):self.write(k,ABSENT)

def materialize(B,diff):
    D=dict(B.final)
    for k,v in diff.items():
        if v is ABSENT:D.pop(k,None)
        else:D[k]=v
    return D

def full(B,edit,final=False):
    e=B.normalized_edit(edit);E=Env(B.candidate_params(e),B.initial,False);C=Counter()
    for t,(ctx,x)in enumerate(B.tape):
        v=step(B.P,E,ctx,x);add_delta(C,B.events[t].factor,v)
    R=dict(status='exact',mode='direct',ratio=ratio(C),changed_factor_classes=sum(n!=0 for n in C.values()),
           stats=dict(recomputed=len(B.tape),reads=E.nread,writes=E.nwrite,param_reads=E.nparam,final_keys=len(E.store),peak_live_keys=E.peak))
    if final:R['final']=E.store
    return R

class Indexed:
    """One scheduled event per dirty key. No unbounded lazy stale entries."""
    def __init__(self):self.a=[];self.pos={};self.serial=0;self.swaps=0
    def __bool__(self):return bool(self.a)
    def __len__(self):return len(self.a)
    def first(self):return self.a[0]
    def swap(self,i,j):
        a=self.a;a[i],a[j]=a[j],a[i]
        self.pos[a[i][2]]=i;self.pos[a[j][2]]=j;self.swaps+=1
    def up(self,i):
        while i:
            j=(i-1)//2
            if self.a[j]<=self.a[i]:break
            self.swap(i,j);i=j
        return i
    def down(self,i):
        n=len(self.a)
        while 2*i+1<n:
            j=2*i+1
            if j+1<n and self.a[j+1]<self.a[j]:j+=1
            if self.a[i]<=self.a[j]:break
            self.swap(i,j);i=j
    def discard(self,k):
        if k not in self.pos:return False
        i=self.pos.pop(k);z=self.a.pop()
        if i<len(self.a):
            self.a[i]=z;self.pos[z[2]]=i;self.down(self.up(i))
        return True
    def insert(self,t,k,z):
        assert k not in self.pos;self.serial+=1
        self.pos[k]=len(self.a);self.a.append((t,self.serial,k,z));self.up(len(self.a)-1)
    def pop(self):
        v=self.a[0];self.discard(v[2]);return v

def frontier(B,edit,final=False,max_events=None,max_work=None):
    """Event frontier. W-first expiry is used ONLY if the entire event is
    skipped; simultaneous direct/R trigger recomputes with original Delta.
    Cap returns unresolved, never a partial ratio as full likelihood."""
    e=B.normalized_edit(edit);T=len(B.tape);stats=dict(recomputed=0,expiry_events=0,expired_keys=0,
            version_queries=0,index_queries=0,heap_push=0,heap_pop=0,reads=0,writes=0,param_reads=0,
            direct_events=0,read_events=0,peak_delta=0,work=0)
    D={};Q=Indexed();P=[];serial=0;C=Counter()
    def push(a,v):
        nonlocal serial
        serial+=1;heappush(a,(v[0],serial,*v[1:]));stats['heap_push']+=1
    def pop(a):
        stats['heap_pop']+=1;return heappop(a)
    def work():
        if max_work is not None and stats['work']>=max_work:raise Limit()
        stats['work']+=1
    def schedule(k,t):
        work()
        if Q.discard(k):stats['heap_pop']+=1
        if k not in D:return
        stats['index_queries']+=1;a=B.next_access(k,t)
        if a is not None:Q.insert(a[0],k,a[1]);stats['heap_push']+=1
        stats['peak_scheduled']=max(stats.get('peak_scheduled',0),len(Q))
    try:
        for k in e:
            work();a=B.uses.get(k,())
            if a:push(P,(a[0],k,0))
        while True:
            work()
            t=min(P[0][0]if P else T,Q.first()[0]if Q else T)
            if t==T:break
            direct=False;reads=False;keys={}
            while P and P[0][0]==t:
                _,_,k,i=pop(P);work();direct=True;a=B.uses[k];i+=1
                if i<len(a):push(P,(a[i],k,i))
            while Q and Q.first()[0]==t:
                _,_,k,z=Q.pop();stats['heap_pop']+=1;work()
                assert k in D;keys[k]=z;reads|=z=='R'
            if not direct and not reads:
                # No actual event divergence; its first write kills each
                # dirty key before any read. No other mutable observation.
                stats['expiry_events']+=1
                for k,z in keys.items():
                    assert z=='W';D.pop(k);stats['expired_keys']+=1
                continue
            if max_events is not None and stats['recomputed']>=max_events:raise Limit()
            stats['recomputed']+=1;stats['direct_events']+=int(direct);stats['read_events']+=int(reads)
            ctx,x=B.tape[t];E=Overlay(B,t,D,e,stats);v=step(B.P,E,ctx,x)
            old=B.events[t];add_delta(C,old.factor,v)
            W=set(old.writes)|set(E.local)
            for k in W:
                work();pre=B.before(k,t);stats['version_queries']+=1
                bv=old.writes.get(k,pre);cv=E.local.get(k,D.get(k,pre))
                if cv==bv:D.pop(k,None)
                else:D[k]=cv
            # All dirty keys not written by either run keep their value.
            # Keys touched now advance their time frontier; unrelated dirty
            # keys retain their old future event without heap rescan.
            for k in W|set(keys):schedule(k,t+1)
            stats['peak_delta']=max(stats['peak_delta'],len(D))
        stats['final_delta']=len(D);stats['heap_swaps']=Q.swaps
        R=dict(status='exact',mode='frontier',ratio=ratio(C),stats=stats,
               changed_factor_classes=sum(n!=0 for n in C.values()))
        if final:R['final']=materialize(B,D);stats['materialized_keys']=len(R['final'])
        return R
    except Limit:
        stats['heap_swaps']=Q.swaps;return dict(status='unresolved',mode='frontier',stats=stats)

class Limit(Exception):pass

def score(B,edit,mode='auto',final=False,max_events=None,max_work=None,fallback=True):
    assert mode in ('auto','direct','frontier')
    e=B.normalized_edit(edit)
    selector=0
    if mode=='auto':
        # If every event is a baseline direct-use trigger, frontier cannot
        # skip a single event, so avoid its extra version/index machinery.
        a=[B.uses.get(k,())for k in e];T=len(B.tape);n=sum(map(len,a))
        if n>=T:
            selector=n
            mode='direct'if len(set(t for z in a for t in z))==T else 'frontier'
        else:mode='frontier'
    if mode=='direct':
        r=full(B,e,final);r['stats']['selector_records']=selector;return r
    r=frontier(B,e,final,max_events,max_work);r['stats']['selector_records']=selector
    if r['status']=='unresolved' and fallback:
        q=full(B,e,final);q['mode']='fallback-direct';q['abandoned_frontier']=r['stats'];return q
    return r

@dataclass(frozen=True)
class Point:
    """Positive proper categorical raw law, no vector materialization for
    teacher-forced one-event mass. Actual alphabet A and dyadic gate."""
    A:int
    value:object
    gate:int
    def __post_init__(self):
        assert self.A>0 and 0<=self.gate<=255 and (self.value is ABSENT or 0<=self.value<self.A)
    def mass(self,x):
        assert 0<=x<self.A
        g=self.gate if self.value is not ABSENT else 0
        return F(256-g,256*self.A)+(F(g,256)if self.value==x else F(0))

class Native:
    """Example learnable discrete address table, recurrent register state,
    endogenous two-hop reads and overwrite/delete/skip learned operations.
    Address IDs used ONLY as equality handles, not numeric features."""
    def __init__(self,A,states,capacity):
        assert A>0 and states>0 and capacity>0
        self.A=A;self.states=states;self.capacity=capacity
    def predict(self,E,ctx):
        prev=E.read(('register',0),self.A);s=E.read(('register',1),0)
        a=E.parameter(('address',prev));u=E.read(('memory',s,a));pred=u
        if u is not ABSENT and E.parameter(('hop',s)):
            b=E.parameter(('address',u));v=E.read(('memory',s,b))
            if v is not ABSENT:pred=v
        return Point(self.A,pred,E.parameter(('gate',s))),(prev,s,a,pred)
    def observe(self,E,ctx,x,aux):
        prev,s,a,pred=aux;op=E.parameter(('write',s))
        if op==1:E.write(('memory',s,a),x)
        elif op==2:E.delete(('memory',s,a))
        else:assert op==0
        E.write(('register',0),x)
        E.write(('register',1),E.parameter(('state',s,int(pred==x))))
    def keys(self):
        return tuple(('address',x)for x in range(self.A+1))+tuple(k for s in range(self.states)for k in
                   (('hop',s),('gate',s),('write',s),('state',s,0),('state',s,1)))
    def validate(self,D):
        assert set(D)==set(self.keys())
        for k,v in D.items():
            lim={'address':self.capacity,'hop':2,'gate':256,'write':3,'state':self.states}[k[0]]
            assert isinstance(v,int)and 0<=v<lim
    def init(self):
        D={('address',x):0 for x in range(self.A+1)}
        for s in range(self.states):
            D['hop',s]=int(s%2==1);D['gate',s]=192;D['write',s]=1
            D['state',s,0]=(s+1)%self.states;D['state',s,1]=0
        return D
    def address_edits(self,D):
        """One shared read/write address partition, one fresh identity
        representative by exact unused-label symmetry. Actual key capacity
        input, no task example recognition. IDs not used numerically."""
        used={D['address',x]for x in range(self.A+1)}
        fresh=next((a for a in range(self.capacity)if a not in used),None)
        V=sorted(used|({fresh}if fresh is not None else set()))
        for x in range(self.A+1):
            k=('address',x)
            for a in V:
                if a!=D[k]:yield {k:a}
    def pack(self,D):
        self.validate(D)
        return b'SRM1'+uv(self.A)+uv(self.states)+uv(self.capacity)+b''.join(uv(D[k])for k in self.keys())
    @staticmethod
    def unpack(w):
        assert w[:4]==b'SRM1';p=4
        def get():
            nonlocal p
            x,p=uvread(w,p);return x
        P=Native(get(),get(),get());D={k:get()for k in P.keys()};assert p==len(w)and P.pack(D)==w
        return P,D

class BlockView:
    """Exact coarse block encoding of logical atomic memory values. A
    partial overwrite is a read-modify-write, not an unconditional kill."""
    def __init__(self,E,layout):self.E=E;self.layout=layout
    def parameter(self,k,default=ABSENT):return self.E.parameter(k,default)
    def read(self,k,default=ABSENT):
        b,j,n=self.layout(k);z=self.E.read(b,(ABSENT,)*n)[j]
        return default if z is ABSENT else z
    def write(self,k,v):
        b,j,n=self.layout(k);a=list(self.E.read(b,(ABSENT,)*n));a[j]=v
        self.E.write(b,tuple(a)if any(x is not ABSENT for x in a)else ABSENT)
    def delete(self,k):self.write(k,ABSENT)

class BlockProgram:
    def __init__(self,P,layout):self.P=P;self.layout=layout
    def predict(self,E,ctx):return self.P.predict(BlockView(E,self.layout),ctx)
    def observe(self,E,ctx,x,aux):return self.P.observe(BlockView(E,self.layout),ctx,x,aux)


def uv(n):
    assert isinstance(n,int)and n>=0
    A=[]
    while n>=128:A.append(128|(n&127));n>>=7
    return bytes(A+[n])
def uvread(w,p):
    a=p;n=0;j=0
    while p<len(w):
        c=w[p];p+=1;n|=(c&127)<<j;j+=7
        if c<128:assert w[a:p]==uv(n);return n,p
    raise ValueError('integer truncation')

def learn_addresses(model,tape,initial_params,max_accept=None,mode='auto',max_events=None,max_work=None):
    """Strict complete raw code-priced coordinate improvement. Actual
    one shared key split/merge affects both queries and writes. Finite
    coordinate neighborhood, not a global architecture optimum."""
    D=dict(initial_params);model.validate(D);H=[];full_gain=F(1);preptime=0.;scoretime=0.;allstats=Counter();accepted=0
    while True:
        oldcp=model.pack(D)
        if max_accept is not None and accepted>=max_accept:
            return dict(status='accept-cap',params=D,cp=oldcp,history=H,gain=full_gain,prep_seconds=preptime,
                        score_seconds=scoretime,stats=dict(allstats))
        a=perf_counter();B=(Plain if mode=='direct'else Trace)(model,tape,D);preptime+=perf_counter()-a
        best=None;v=F(1);n=0
        for e in model.address_edits(D):
            q=B.candidate_params(e);cp=model.pack(q);a=perf_counter();r=score(B,e,mode,max_events=max_events,max_work=max_work)
            scoretime+=perf_counter()-a;assert r['status']=='exact';n+=1
            z=r['ratio']*F(2)**(-8*(len(cp)-len(oldcp)))
            allstats['candidates']+=1;allstats['recomputed']+=r['stats']['recomputed']
            allstats['full_events_available']+=len(B.tape);allstats['fallbacks']+=int(r['mode']=='fallback-direct')
            if 'abandoned_frontier'in r:allstats['abandoned_recomputed']+=r['abandoned_frontier']['recomputed']
            if z>v:v=z;best=(q,e,r)
        if best is None:return dict(status='coordinate-stationary',params=D,cp=oldcp,history=H,gain=full_gain,prep_seconds=preptime,
                                    score_seconds=scoretime,stats=dict(allstats),final_menu=n)
        D,e,r=best;accepted+=1;full_gain*=r['ratio'];H.append(dict(edit=repr(e),ratio=r['ratio'],price_ratio=v,menu=n,
                                      recomputed=r['stats']['recomputed'],bytes=len(model.pack(D))))

if __name__=='__main__':
    import random,json,math,resource
    # Directed control: overwrite expiry is legal only if whole event skipped.
    class Toy:
        def predict(self,E,c):
            if c==0:E.write('x',E.parameter('v'))
            elif c==1:E.write(E.parameter('dest'),0)
            elif c==3:E.delete('x')
            q=E.read('x',0) if c!=0 else 0
            return Point(2,q,128),None
        def observe(self,E,c,x,a):pass
    B=Trace(Toy(),[(0,0),(1,0),(2,1),(3,0),(2,0)],{'v':0,'dest':'x'})
    r=score(B,{'v':1},'frontier',True);q=full(B,{'v':1},True)
    assert r['ratio']==q['ratio'] and r['final']==q['final'] and r['stats']['expired_keys']==1
    r=score(B,{'v':1,'dest':'y'},'frontier',True);q=full(B,{'v':1,'dest':'y'},True)
    assert r['ratio']==q['ratio'] and r['final']==q['final'] and r['stats']['read_events']>=1
    checks=2
    # True worst-case recurrence cascade from a single initial parameter.
    class Cascade:
        def predict(self,E,c):
            if not c:E.write('s',E.parameter('v'))
            return Point(2,E.read('s'),128),None
        def observe(self,E,c,x,a):pass
    B=Trace(Cascade(),[(i,0)for i in range(30)],{'v':0})
    r=frontier(B,{'v':1},True);q=full(B,{'v':1},True)
    assert r['stats']['recomputed']==30 and r['ratio']==q['ratio'] and r['final']==q['final'];checks+=1
    # Heap random operations.
    rng=random.Random(12026);Q=Indexed();Z={}
    for i in range(100):
        k=rng.randrange(12)
        if k in Z:
            assert Q.discard(k);Z.pop(k)
        else:
            n=rng.randrange(20);Q.insert(n,k,'R');Z[k]=n
        assert len(Q)==len(Z)
        if Z:assert Q.first()[0]==min(Z.values())
        checks+=1
    # General dynamic learned addresses, state, overwrite/deletes and new
    # parameter-use branches; compare entire candidate state and factors.
    for it in range(20):
        A=3+rng.randrange(5);m=Native(A,2+rng.randrange(3),2+rng.randrange(5));D=m.init()
        for k in m.keys():
            lim={'address':m.capacity,'hop':2,'gate':256,'write':3,'state':m.states}[k[0]]
            D[k]=rng.randrange(lim)
        tape=[(None,rng.randrange(A))for _ in range(40)]
        B=Trace(m,tape,D)
        for n in range(8):
            E={}
            for k in rng.sample(list(m.keys()),1+rng.randrange(4)):
                lim={'address':m.capacity,'hop':2,'gate':256,'write':3,'state':m.states}[k[0]]
                E[k]=rng.randrange(lim)
            a=frontier(B,E,True);b=full(B,E,True)
            assert a['ratio']==b['ratio'] and a['final']==b['final']
            assert a['stats']['recomputed']<=len(tape)
            checks+=1
    # Exact coordinate refinement control: group controller fields and all
    # addresses of each state row; same model, coarse partial write RMW.
    m=Native(6,3,7);D=m.init()
    for x in range(7):D['address',x]=x
    t0=[(None,rng.randrange(6))for _ in range(80)]
    def layout(k):
        if k[0]=='register':return ('block-register',),k[1],2
        return ('block-memory',k[1]),k[2],m.capacity
    fine=Trace(m,t0,D);coarse=Trace(BlockProgram(m,layout),t0,D)
    assert [e.factor for e in fine.events]==[e.factor for e in coarse.events]
    blocks=[]
    for e in rng.sample(list(m.address_edits(D)),12):
        a=frontier(fine,e);b=frontier(coarse,e)
        assert a['ratio']==b['ratio'] and a['stats']['recomputed']<=b['stats']['recomputed']
        blocks.append((a['stats']['recomputed'],b['stats']['recomputed']));checks+=1
    # Corpus-free sparse address-edit workload, preregistered random tape
    # and uniform candidate sampling, no selection using measured speed.
    m=Native(64,3,65);D=m.init()
    for x in range(65):D['address',x]=x
    tape=[(None,rng.randrange(64))for i in range(2048)]
    a=perf_counter();B=Trace(m,tape,D);prep=perf_counter()-a
    M=list(m.address_edits(D));menu=rng.sample(M,16)
    a=perf_counter();R=[frontier(B,e)for e in menu];ft=perf_counter()-a
    a=perf_counter();plain=Plain(m,tape,D);plain_prep=perf_counter()-a
    a=perf_counter();S=[full(plain,e)for e in menu];dt=perf_counter()-a
    assert all(r['ratio']==s['ratio']for r,s in zip(R,S));checks+=len(menu)
    st=Counter()
    for r in R:st.update(r['stats'])
    # All-event direct parameter triggers avoid extra index route.
    E={('gate',s):128 for s in range(m.states)}
    a=score(B,E);assert a['mode']=='direct'and a['ratio']==frontier(B,E)['ratio'];checks+=1
    e=menu[0];r=score(B,e,max_events=0,fallback=False);assert r['status']=='unresolved'
    r=score(B,e,max_events=0);assert r['mode']=='fallback-direct' and r['ratio']==full(B,e)['ratio'];checks+=1
    # Actual discrete shared address acquisition from scratch on an explicitly
    # constructed raw source: random single-cycle successor law with 1/16
    # independent uniform noise. No source states/labels given to learner.
    rng=random.Random(3126);A=6;perm=list(range(A));rng.shuffle(perm)
    succ={x:y for x,y in zip(perm,perm[1:]+perm[:1])}
    x=rng.randrange(A);tape2=[]
    for i in range(128):
        tape2.append((None,x));x=rng.randrange(A)if rng.randrange(16)==0 else succ[x]
    m2=Native(A,2,A);D0=m2.init()
    a=perf_counter();L=learn_addresses(m2,tape2,D0,max_accept=None);train=perf_counter()-a
    assert L['status']=='coordinate-stationary'
    P,D1=Native.unpack(L['cp']);assert D1==L['params']
    B0=Trace(m2,tape2,D0);gain=full(B0,{k:v for k,v in D1.items()if v!=D0[k]})['ratio']
    assert gain==L['gain'] and gain>=1;checks+=1
    a=perf_counter();L0=learn_addresses(m2,tape2,D0,max_accept=None,mode='direct');train0=perf_counter()-a
    assert L0['cp']==L['cp'] and L0['gain']==L['gain'] and L0['status']==L['status'];checks+=1
    def log(v):return math.log(v.numerator)-math.log(v.denominator)
    print(json.dumps(dict(checks=checks,workload_events=len(tape),candidates=len(menu),baseline=B.stats,
     prep_seconds=prep,plain_prep_seconds=plain_prep,frontier_seconds=ft,direct_seconds=dt,total_frontier_stats=dict(st),
     peak_candidate_delta=max(z['stats']['peak_delta']for z in R),peak_candidate_scheduled=max(z['stats'].get('peak_scheduled',0)for z in R),
     coordinate_refinement=dict(candidates=len(blocks),fine_events=sum(x for x,y in blocks),coarse_events=sum(y for x,y in blocks)),
     learning=dict(events=len(tape2),status=L['status'],accepted=len(L['history']),history=[dict(edit=z['edit'],ratio_log=log(z['ratio']),
     priced_log=log(z['price_ratio']),menu=z['menu'],recomputed=z['recomputed'],bytes=z['bytes'])for z in L['history']],
     initial_bytes=len(m2.pack(D0)),final_bytes=len(L['cp']),checkpoint=L['cp'].hex(),gain_log=log(gain),
     final_addresses=[D1['address',x]for x in range(A+1)],prep_seconds=L['prep_seconds'],score_seconds=L['score_seconds'],
     total_seconds=train,direct_total_seconds=train0,direct_prep_seconds=L0['prep_seconds'],direct_score_seconds=L0['score_seconds'],stats=L['stats'],final_menu=L['final_menu']),maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)))
