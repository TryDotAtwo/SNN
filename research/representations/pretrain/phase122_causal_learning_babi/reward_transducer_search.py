"""Exact finite source quotient for pure direct-arm subsequential transducer birth.

No observed donor-output labels. Each supplied launch has a causal input x,
remaining observed suffix, and positive relative base-prefix coefficients.
The existing raw likelihood is a positive finite acyclic chart. New direct
arm at a launch is available iff the decoded transducer emits nonempty bytes;
its normalizer receives a constant ticket, independent of emitted word.
The full chart, not a conditional label likelihood, is the objective.

The action monoid over the finite raw-prefix/censor observer is finite. Any
literal fragment can be replaced by a shortest representative with identical
transition action and nonempty bit. Under the declared sparse fixed-width-state
codec (default identity/stay, terminal epsilon), compare default explicitly.
No arbitrary output length restriction. All observed topology partitions up to
admitted state cap, and all action choices, have a no-dearer representative.
Equal FIT action does NOT imply future function equality.

Named work/records only, no total Python memory/limb/wall theorem. On refusal
return the best exact decoded artifact and the unresolved saturated bound.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import deque,Counter
from itertools import product
import time

class Refuse(Exception):pass
class Meter:
    def __init__(self,work,records,seconds=None):
        if min(work,records)<0:raise ValueError('negative cap')
        self.work=0;self.cap=work;self.records=records;self.peak=0
        self.end=None if seconds is None else time.monotonic()+seconds
    def charge(self,n=1,records=0):
        if n<0 or records<0:raise ValueError('negative charge')
        if self.work+n>self.cap or records>self.records or (self.end is not None and time.monotonic()>self.end):raise Refuse('named work/records/deadline')
        self.work+=n;self.peak=max(self.peak,records)

def uv(x):
    if x<0:raise ValueError('uint')
    b=bytearray()
    while x>=128:b.append(128|(x&127));x>>=7
    b.append(x);return bytes(b)
def blob(x):return uv(len(x))+x
def width(n):return ((n-1).bit_length()+7)//8

class Reader:
    def __init__(self,b):self.b=bytes(b);self.i=0
    def raw(self,n):
        if n<0 or self.i+n>len(self.b):raise ValueError('truncated')
        x=self.b[self.i:self.i+n];self.i+=n;return x
    def uint(self):
        j=self.i;x=0;shift=0
        while True:
            a=self.raw(1)[0];x|=(a&127)<<shift;shift+=7
            if a<128:break
        if self.b[j:self.i]!=uv(x):raise ValueError('noncanonical uint')
        return x
    def num(self,w):return int.from_bytes(self.raw(w),'little')
    def word(self):return self.raw(self.uint())

@dataclass(frozen=True)
class Transducer:
    n:int
    edits:tuple  # sorted nondefault (src,input,dst,emitted bytes)
    final:tuple # sorted nonempty (state,emitted bytes)
    def __post_init__(self):
        if self.n<1:raise ValueError('empty state set')
        E=tuple(sorted((q,a,r,bytes(z)) for q,a,r,z in self.edits));G=tuple(sorted((q,bytes(z))for q,z in self.final))
        if len({(q,a)for q,a,_,_ in E})!=len(E)or len({q for q,_ in G})!=len(G):raise ValueError('duplicate cell')
        if any(not(0<=q<self.n and 0<=r<self.n and 0<=a<256)or(q==r and z==bytes([a]))for q,a,r,z in E):raise ValueError('noncanonical transition')
        if any(not(0<=q<self.n)or not z for q,z in G):raise ValueError('noncanonical final')
        object.__setattr__(self,'edits',E);object.__setattr__(self,'final',G)
    def output(self,x):
        E={(q,a):(r,z)for q,a,r,z in self.edits};G=dict(self.final);q=0;z=[]
        for a in x:q,t=E.get((q,a),(q,bytes([a])));z.append(t)
        z.append(G.get(q,b''));return b''.join(z)
    def wire(self):
        w=width(self.n);r=lambda x:x.to_bytes(w,'little')
        return b'RFT1'+uv(self.n)+uv(len(self.edits))+b''.join(r(q)+bytes([a])+r(t)+blob(z)for q,a,t,z in self.edits)+uv(len(self.final))+b''.join(r(q)+blob(z)for q,z in self.final)
    @classmethod
    def read(cls,b):
        R=Reader(b)
        if R.raw(4)!=b'RFT1':raise ValueError('tag')
        n=R.uint()
        if n<1:raise ValueError('states')
        w=width(n);E=tuple((R.num(w),R.raw(1)[0],R.num(w),R.word())for _ in range(R.uint()));G=tuple((R.num(w),R.word())for _ in range(R.uint()))
        T=cls(n,E,G)
        if R.i!=len(R.b)or T.wire()!=R.b:raise ValueError('not canonical')
        return T

class Observer:
    """Disjoint complete-prefix vs strict-censor outcomes, no hypothetical suffix.

    At a live node depth d>0, every descendant terminal launch has complete
    output match at d; every strict ancestor terminal has strict censor match.
    Mismatch edges enter absorbing sink carrying all terminal ancestors incl
    current. Thus after first forbidden factor, all live states absorb.
    """
    def __init__(self,suffixes,C,limit=None):
        if limit is not None and limit<1:raise ValueError("output prefix limit")
        self.edges=[{}];self.term=[0];self.support=[0];self.depth=[0];self.parent=[-1]
        for i,x in enumerate(suffixes):
            if not x:raise ValueError('empty remaining suffix')
            q=0
            for a in (x if limit is None else x[:limit]):
                if a not in self.edges[q]:
                    C.charge(1,4*(len(self.edges)+1))
                    self.edges[q][a]=len(self.edges);self.edges.append({});self.term.append(0);self.support.append(0);self.parent.append(q);self.depth.append(self.depth[q]+1)
                else:C.charge()
                q=self.edges[q][a]
            self.support[q]|=1<<i
            if limit is None or len(x)<=limit:self.term[q]|=1<<i
        self.live=len(self.edges);self.below=list(self.support);self.strict=[0]*self.live
        for q in range(1,self.live):p=self.parent[q];self.strict[q]=self.strict[p]|self.term[p]
        for q in reversed(range(1,self.live)):self.below[self.parent[q]]|=self.below[q]
        self.labels=[(self.depth[q],self.below[q],self.strict[q])for q in range(self.live)]
        self.sink={}
        for q in range(self.live):
            s=self.strict[q]|self.term[q]
            if s not in self.sink:self.sink[s]=len(self.labels);self.labels.append((0,0,s))
        self.n=len(self.labels);self.alphabet=tuple(sorted({a for e in self.edges for a in e}));self.maps={}
        C.charge(self.live,self.n)
    def byte(self,a):
        if a not in self.maps:self.maps[a]=tuple(self.edges[q].get(a,self.sink[self.strict[q]|self.term[q]]) if q<self.live else q for q in range(self.n))
        return self.maps[a]
    def action(self,z):
        p=tuple(range(self.n))
        for a in z:
            m=self.byte(a);p=tuple(m[q]for q in p)
        return p,bool(z)
    def bank(self,C,maxlen=None):
        # All off-alphabet bytes have exactly same action. Their cheapest literal
        # representative is the least such byte, but physical default is separate.
        absent=next((a for a in range(256)if a not in self.alphabet),None)
        A=tuple(sorted(self.alphabet+(()if absent is None else(absent,))))
        M=[(a,self.byte(a))for a in A];I=(tuple(range(self.n)),False);R={I:b''};Q=deque([I]);peak=self.n
        while Q:
            x=Q.popleft();z=R[x]
            if maxlen is not None and len(z)>=maxlen:continue
            for a,m in M:
                C.charge(self.n,(len(R)+len(M))*self.n)
                y=tuple(m[q]for q in x[0]),True
                if y not in R:
                    C.charge(0,(len(R)+1+len(M))*self.n)
                    R[y]=z+bytes([a]);Q.append(y);peak=max(peak,len(R)*self.n)
        return tuple(sorted(R.items(),key=lambda x:(len(x[1]),x[1]))),dict(actions=len(R),states=self.n,named_action_records=peak)
    def effect(self,state,nonempty,i):
        if not nonempty:return -1 # unavailable
        d,c,s=self.labels[state];bit=1<<i
        if c&bit and d:return d
        if s&bit:return -2 # strict censor
        return 0 # available, mismatch

@dataclass(frozen=True)
class Launch:
    x:bytes
    remaining:bytes
    destinations:tuple # one per complete consumed length 1..len(remaining)
    inverse:tuple      # 1/B(remaining[:j]) for actual causal base
    terminal:int       # strict-censor target (typically raw doc sink)
    def __post_init__(self):
        object.__setattr__(self,'x',bytes(self.x));object.__setattr__(self,'remaining',bytes(self.remaining));object.__setattr__(self,'destinations',tuple(self.destinations));object.__setattr__(self,'inverse',tuple(map(F,self.inverse)))
        if not self.remaining or len(self.destinations)!=len(self.remaining)or len(self.inverse)!=len(self.remaining)or any(x<=0 for x in self.inverse):raise ValueError('launch shape')

@dataclass(frozen=True)
class Row:
    Z:F
    arcs:tuple
    launch:Launch|None=None
    def __post_init__(self):
        object.__setattr__(self,'Z',F(self.Z));object.__setattr__(self,'arcs',tuple((j,F(x))for j,x in self.arcs))
        if self.Z<=0 or any(x<0 for j,x in self.arcs):raise ValueError('positive chart')

class Ledger:
    """Node rows topological; None means terminal value1. Raw properness and
    inverse continuation supplied by caller, not inferred from observed chart.
    Roots (node, positive integer repetition) independent external reset docs.
    `oracle` actual proved raw *ratio* upper relative to baseline, optional.
    """
    def __init__(self,rows,roots,oracle=None):
        self.rows=tuple(rows);self.roots=tuple(roots);self.active={};self.x=[];self.suffix=[]
        for i,R in enumerate(self.rows):
            if R is None:continue
            if any(not i<j<len(self.rows)for j,_ in R.arcs):raise ValueError('noncausal old arc')
            if R.launch:
                L=R.launch
                if any(not i<j<len(self.rows)for j in L.destinations+(L.terminal,)):raise ValueError('noncausal new arc')
                self.active[i]=len(self.x);self.x.append(L.x);self.suffix.append(L.remaining)
        if any(not(0<=i<len(self.rows))or not isinstance(n,int)or n<1 for i,n in self.roots):raise ValueError('roots')
        self.old=self.score({},F(0));self.oracle=None if oracle is None else F(oracle)
        if self.old<=0 or self.oracle is not None and self.oracle<1:raise ValueError('old/upper')
    def score(self,options,ticket):
        """Each launch local set of possible decoded effects (safe relaxation).
        Effects -1 unavailable, -2 strict, 0 mismatch, l>0 complete prefix.
        """
        t=F(ticket);V=[F(1)]*len(self.rows)
        if t<0:raise ValueError('ticket')
        for i in reversed(range(len(self.rows))):
            R=self.rows[i]
            if R is None:continue
            z=sum((x*V[j]for j,x in R.arcs),F(0));L=R.launch
            if t==0 or L is None:V[i]=z/R.Z;continue
            O=options[self.active[i]]
            def one(o):
                if o==-1:return z/R.Z
                if o==-2:return(z+t*L.inverse[-1]*V[L.terminal])/(R.Z+t)
                if o==0:return z/(R.Z+t)
                if not 1<=o<=len(L.remaining):raise ValueError('bad effect')
                return(z+t*L.inverse[o-1]*V[L.destinations[o-1]])/(R.Z+t)
            V[i]=max(map(one,O))
        y=F(1)
        for i,n in self.roots:y*=V[i]**n
        return y
    def decoded(self,T,ticket):
        # Independent bytes-level replay, not action quotient.
        out={x:T.output(x)for x in set(self.x)};O={}
        for i,(x,r)in enumerate(zip(self.x,self.suffix)):
            z=out[x]
            O[i]=(-1 if not z else len(z)if r.startswith(z)else -2 if z.startswith(r)else 0,)
        return self.score(O,ticket)/self.old

class Topologies:
    """First-use canonical state partition of observed input trie; no latent
    label inferred. Fixed-width state IDs make renaming fee invariant.
    """
    def __init__(self,X,C):
        self.X=tuple(sorted(set(X)));self.edges=[{}];self.ends={}
        for x in self.X:
            q=0
            for a in x:
                C.charge()
                if a not in self.edges[q]:self.edges[q][a]=len(self.edges);self.edges.append({})
                q=self.edges[q][a]
            self.ends[x]=q
        # Parent already discovered in the insertion-order trie.
        self.order=tuple((q,a,r)for q,e in enumerate(self.edges)for a,r in sorted(e.items()))
    def enumerate(self,S,C):
        trace=[-1]*len(self.edges);trace[0]=0;E={}
        def go(i,k):
            C.charge(1,len(trace)+len(E))
            if i==len(self.order):
                G={x:trace[z]for x,z in self.ends.items()}
                # All observed states reachable, row outputs not yet selected.
                yield k,dict(E),G
                return
            p,a,q=self.order[i];h=trace[p]
            if h<0:raise AssertionError('trie chronology')
            key=h,a
            if key in E:
                trace[q]=E[key];yield from go(i+1,k);return
            for r in range(min(S,k+1)):
                E[key]=r;trace[q]=r;yield from go(i+1,max(k,r+1));del E[key]
        yield from go(0,1)

@dataclass(frozen=True)
class Choice:
    action:tuple
    z:bytes
    fee:int

class Fixed:
    def __init__(self,n,E,G,B,O,L,C):
        self.n=n;self.E=E;self.G=G;self.O=O;self.L=L
        K=tuple(sorted(E))+tuple((q,256)for q in sorted(set(G.values())));self.K=K;self.idx={k:i for i,k in enumerate(K)};self.dom=[];w=width(n)
        for q,a in K:
            final=a==256;default=b''if final else bytes([a]);can=final or E[q,a]==q;dact=O.action(default)
            # For nondefault row, actual fee monotone in fragment length. Include
            # default special even if another literal is shortest same action.
            self.dom.append(tuple(Choice(act,default if can and act==dact else z,0 if can and act==dact else (w if final else 2*w+1)+len(blob(z))) for act,z in B))
        self.seq={}
        for x,f in G.items():
            q=0;s=[]
            for a in x:s.append(self.idx[q,a]);q=E[q,a]
            if q!=f:raise AssertionError('trace')
            self.seq[x]=tuple(s+[self.idx[q,256]])
        self.uses=Counter(i for x in L.x for i in self.seq[x]);C.charge(sum(map(len,self.dom)),sum(map(len,self.dom)))
    def project(self,C,mode='auto'):
        """Exact contextual action quotient in the declared finite domains.

        For each donor trace, forward reachability relaxes tied occurrences.
        Reverse residual classes distinguish all output effects at this donor's
        launches, under every remaining independently chosen fragment. Two
        choices of a shared row with identical action on those residual classes
        at *every* occurrence are interchangeable jointly (replace one
        occurrence at a time in the relaxed product). Keep cheapest real row;
        shrinking nondefault counts cannot increase header fee.

        The auto selector compares named full-projection upper to an exhaustive
        menu-size proxy, not a prediction of actual B&B cost. Optional resource
        refusal before allocation falls back to unprojected exact domains.
        """
        D=self.dom;N=2*self.O.n;occ=sum(map(len,self.seq.values()));links=N*sum(len(D[k])for S in self.seq.values()for k in S)
        prep=3*links+N*len(self.L.x)+N*occ+len(D)
        rec=links+N*(occ+len(self.seq))+sum(map(len,D))
        count=1
        for d in D:count=min(prep+1,count*len(d))
        if mode is False or prep>C.cap-C.work or rec>C.records or mode=='auto' and count<=prep:return False,0
        C.charge(0,rec);Sigs=[[[]for _ in d]for d in D];I={x:[]for x in self.seq}
        for i,x in enumerate(self.L.x):I[x].append(i)
        def dest(A,q,u):return A.action[0][q],u or A.action[1]
        for x,S in self.seq.items():
            Fwd=[{(0,False)}]
            for k in S:
                A=Fwd[-1];C.charge(len(A)*len(D[k]),rec)
                Fwd.append({dest(z,q,u)for q,u in A for z in D[k]})
            # Terminal vector includes *every launch* with this donor, so
            # complete endpoint and strict-censor distinctions are preserved.
            labels={};right={}
            for q,u in sorted(Fwd[-1]):
                C.charge(len(I[x]),rec)
                a=tuple(self.O.effect(q,u,i)for i in I[x]);right[q,u]=labels.setdefault(a,len(labels))
            for p in reversed(range(len(S))):
                k=S[p];left={};labels={}
                for q,u in sorted(Fwd[p]):
                    C.charge(2*len(D[k]),rec)
                    a=tuple(right[dest(z,q,u)]for z in D[k]);left[q,u]=labels.setdefault(a,len(labels))
                    for j,b in enumerate(a):Sigs[k][j].append(b)
                right=left
        new=[]
        for A,B in zip(D,Sigs):
            R={}
            for z,b in zip(A,B):
                b=tuple(b);old=R.get(b)
                if old is None or (z.fee,len(z.z),z.z)<(old.fee,len(old.z),old.z):R[b]=z
            new.append(tuple(sorted(R.values(),key=lambda z:(z.fee,len(z.z),z.z))))
        self.dom=new;return True,sum(map(len,D))-sum(map(len,new))
    def minfee(self,D):
        v=[min(self.dom[i][j].fee for j in s)for i,s in enumerate(D)]
        nt=sum(f>0 for (q,a),f in zip(self.K,v)if a!=256);nf=sum(f>0 for(q,a),f in zip(self.K,v)if a==256)
        return 4+len(uv(self.n))+len(uv(nt))+len(uv(nf))+sum(v)
    def model(self,D):
        E=[];G=[]
        for i,(q,a)in enumerate(self.K):
            if len(D[i])!=1:raise ValueError('partial')
            z=self.dom[i][D[i][0]].z
            if a==256:
                if z:G.append((q,z))
            elif self.E[q,a]!=q or z!=bytes([a]):E.append((q,a,self.E[q,a],z))
        return Transducer(self.n,tuple(E),tuple(G))
    def options(self,D,C):
        P={}
        for x,S in self.seq.items():
            A={(0,False)}
            for k in S:
                C.charge(len(A)*len(D[k]),2*self.O.n)
                A={(self.dom[k][v].action[0][q],u or self.dom[k][v].action[1])for q,u in A for v in D[k]}
            P[x]=A
        return {i:tuple({self.O.effect(q,u,i)for q,u in P[x]})for i,x in enumerate(self.L.x)}

def fit(L,rate,byte_cap,work,records,seconds=None,state_cap=None,project="auto"):
    """Exact optimization of whole finite source chart over RFT1 + separate
    reduced positive ULEB odds (actual payload fee counted), or OFF. `byte_cap`
    is hard actual extension bytes for this codec. Wrapper fees external must
    be included separately in a deployed comparison. `state_cap` narrows menu.
    If interrupted, global oracle (if provided) is a sound remaining upper.
    """
    rate=F(rate)
    if rate<=0 or byte_cap<0:raise ValueError('rate/cap')
    C=Meter(work,records,seconds);rf=len(uv(rate.numerator))+len(uv(rate.denominator));best=None;paid=F(1);raw=F(1);complete=False;stat=Counter();meta={}
    # n reachable states require at least n-1 nondefault moved transitions;
    # each costs >=2 bytes even with fixed-width state0 encoding. Seven-byte
    # RFT1 minimum header + separate odds. No hidden arbitrary state ceiling.
    S=1+(byte_cap-rf-7)//2
    if state_cap is not None:S=min(S,state_cap)
    if S<1:return dict(model=None,paid=paid,raw=raw,complete=True,upper=paid,work=0)
    upper=None if L.oracle is None else max(F(1),L.oracle/(1<<(8*(7+rf))))
    try:
        frag=max(1,byte_cap-rf-8);out=(max(map(len,L.x),default=0)+1)*frag
        O=Observer(L.suffix,C,out);B,meta=O.bank(C,frag);T=Topologies(L.x,C)
        meta.update(physical_fragment_cap=frag,physical_output_cap=out)
        for n,E,G in T.enumerate(S,C):
            stat['topologies']+=1;A=Fixed(n,E,G,B,O,L,C);p,removed=A.project(C,project);stat['projection_runs']+=p;stat['projected_choices']+=removed;D=tuple(tuple(range(len(x)))for x in A.dom)
            # DFS stack; count explicit frontier vectors separately from monoid.
            Q=[D]
            while Q:
                C.charge(1,len(B)*O.n+sum(sum(map(len,R))for R in Q));D=Q.pop();stat['boxes']+=1
                f=A.minfee(D)+rf
                if f>byte_cap:stat['cost_pruned']+=1;continue
                if upper is not None and upper<=paid:stat['global_pruned']+=1;continue
                v=L.score(A.options(D,C),rate)/L.old/(1<<(8*f))
                if v<=paid:stat['raw_pruned']+=1;continue
                if all(len(s)==1 for s in D):
                    X=A.model(D);Y=Transducer.read(X.wire());assert len(Y.wire())+rf==f
                    y=L.decoded(Y,rate);assert y/(1<<(8*f))==v
                    best=Y;paid=v;raw=y;stat['accepted']+=1;continue
                k=max((i for i,s in enumerate(D)if len(s)>1),key=lambda i:(A.uses[i]*len(D[i]),-i))
                # Binary split avoids unadmitted giant frontier; cheapest choice
                # visited first but no unproven pruning on this heuristic.
                s=tuple(sorted(D[k],key=lambda j:(A.dom[k][j].fee,A.dom[k][j].z)));m=len(s)//2
                Q.append(D[:k]+(s[m:],)+D[k+1:]);Q.append(D[:k]+(s[:m],)+D[k+1:])
        complete=True;upper=paid
    except(Refuse,RecursionError):pass
    return dict(model=best,paid=paid,raw=raw,complete=complete,upper=upper,work=C.work,peak_named=C.peak,stats=dict(stat),bank=meta,state_cap=S)
