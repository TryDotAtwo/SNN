"""Actual raw-source RLC1 role/call proposals BEFORE counterpart queries.

Use actual public FNG atom postings and next raw byte support (role is
staged AFTER observed trigger), not supplied alignments/labels. One
reusable self-addressed role scope across arbitrary offered equality
guards and public key projections; latest/all causal prior handles,
current/previous capture. Nonmatching/unknown scopes explicit. General
multi-namespace/inverse keys external finite proposals, not excluded.
No data/run by author. All supplied Model gates/coefficients here are
structural placeholders; paired query + actual tied fit required.
"""
from array import array
from dataclasses import dataclass,replace
from fractions import Fraction as F
from collections import Counter,defaultdict
from itertools import combinations
from bisect import bisect_right
from math import gcd
from latent_role_program import Model,Role,Writer,Selector,Call,Op,Use,Variable,role_sign,target_query_only_box
from pst_structured_memory_model import KeySpec,event,guard_wire
from pst_memory_bridge import Guard,FIELDS
from causal_native_package import u,blob
from predictive_state_operations import Refused,ticks
from semantic_shared_renewal_io import Unresolved
from role_fourier_bound import Moment,Spectrum,rank_bound
from pim_gate_select import Edge,nearest,cap_for

def floor(x):return x.numerator//x.denominator
def ceil(x):return -floor(-x)

def role_floor(old,g):
    # Mandatory actual one-role RLC header and smallest role record.
    # Pair bytes/strength1 both minimal, no writer/call/op is weaker
    # than every active single-role descendant; not multi-role prune.
    return 4+len(u(len(old)))+len(u(0))+len(u(1))+len(blob(Role(g,(0,1)).wire()))

class AtomPostings:
    """Public immutable packed leaf/raw support only: does not
    materialize any FNG or DGR probability. Stable sort of actual atom
    IDs produces chronological slice postings. General sparse fallback
    uses the same actual tape if packed route is not admitted."""
    def __init__(self,S,W):
        self.T=S.tape;self.W=W;self.O=tuple(S.O);T=self.T;N=T.N
        try:
            import numpy as np
            if getattr(T,'leaf',None)is None or type(getattr(T,'raw',None))is not bytes:raise Refused('no actual packed public tape')
            S.phys.admit(40*N) # named packed sort peak estimate; AS authoritative
            W.charge(N*max(1,N.bit_length()),N,'actual packed public atom sort')
            X=np.frombuffer(T.leaf,dtype='<u4');Y=np.frombuffer(T.raw,dtype=np.uint8)
            K=(X.astype(np.uint64)<<8)|Y;I=np.argsort(K,kind='stable');Z=K[I]
            B=np.r_[0,np.flatnonzero(Z[1:]!=Z[:-1])+1,N]if N else np.array([0])
            self.atoms=tuple((int(Z[a])>>8,int(Z[a])&255)for a in B[:-1]);self.post=tuple(I[a:b]for a,b in zip(B,B[1:]))
            self.order=I;del X,Y,K,Z,B
        except (Refused,MemoryError,OSError,ImportError):
            A=defaultdict(lambda:array('Q'));p=0
            for d in T.docs:
                for k in d:
                    W.charge(1,p+len(A),'actual sparse public atom postings');A[k].append(p);p+=1
            if p!=N:raise ValueError('actual public atom support extent')
            self.atoms=tuple(sorted(A));self.post=tuple(A[k]for k in self.atoms);self.order=None
        self.ids={a:i for i,a in enumerate(self.atoms)};self.records=N+len(self.atoms)*3
    def positions(self,A):
        from heapq import merge
        A=tuple(A);N=self.T.N
        if len(A)==len(self.atoms):return range(N),'implicit all positions'
        m=len(A);n=sum(len(self.post[i])for i in A);cost=n*max(1,m.bit_length())+m
        if cost<=N:
            self.W.charge(cost,kind='actual sparse public posting merge')
            return merge(*(self.post[i]for i in A)),'packed public posting merge'
        V=set(A)
        def scan():
            p=0
            for d in self.T.docs:
                for k in d:
                    self.W.charge(1,kind='actual dense public guard membership')
                    if self.ids[k]in V:yield p
                    p+=1
        return scan(),'dense public guard scan'

class GuardAtlas:
    def __init__(self,S,P,W,record_cap):
        if P.T is not S.tape or tuple(P.O)!=tuple(S.O):raise ValueError('actual same packed public atom postings')
        self.S=S;self.P=P;self.W=W;self.cap=record_cap;self.E=tuple(event(S.M,0,*k)for k in P.atoms)
        self.H={};self.records=0;self.raw_view=None;self.ends=None
        packet=getattr(S,'packet',None)
        if packet is not None and type(packet.raw)is bytes:
            import numpy as np
            self.raw_view=np.frombuffer(packet.raw,dtype=np.uint8)
            self.ends=np.asarray(S.O[1:],dtype=np.uint64)
    def atoms(self,g):
        return tuple(i for i,e in enumerate(self.E)if g is None or g.matches(e))
    def atom_hist(self,i):
        if i in self.H:return self.H[i]
        S=self.S;H=Counter();A=self.P.post[i]
        if hasattr(self.P,'next_hist'):
            # Owner's complete actual source-bound next-target CSR.
            q=tuple(self.P.next_hist(i))
            if any(type(y)is not int or type(n)is not int or not 0<=y<256 or n<1 for y,n in q)or tuple(sorted(set(q)))!=q or len({y for y,n in q})!=len(q):raise ValueError('actual canonical next-target histogram')
            self.W.charge(len(q),self.records+len(q),'actual shared next-target atom histogram')
        elif self.raw_view is not None and len(A):
            import numpy as np
            # actual packed temporary preadmission; constant handful
            # of uint64 vectors and masks; hard AS remains authority.
            S.phys.admit(8*8*len(A)+8*256)
            self.W.charge(len(A)+256,self.records+len(A),'actual packed raw next-byte atom support')
            J=np.frombuffer(A,dtype=np.dtype('u'+str(A.itemsize))).astype(np.uint64)+1
            k=np.searchsorted(self.ends,J,side='left')
            v=J[J!=self.ends[k]].astype(np.intp)
            h=np.bincount(self.raw_view[v],minlength=256)
            q=tuple((int(y),int(h[y]))for y in np.flatnonzero(h))
        else:
            for t in A:
                d=bisect_right(S.O,t)-1
                if t+1<S.O[d+1]:H[S.raw[d][t+1-S.O[d]]]+=1
                self.W.charge(1,self.records+len(H),'actual raw next-byte support at public atom')
            q=tuple(sorted(H.items()))
        if self.records+len(q)<=self.cap:self.H[i]=q;self.records+=len(q)
        return q
    def hist(self,A):
        H=Counter()
        for i in A:H.update(dict(self.atom_hist(i)))
        return H
    def upper(self,A):
        H=self.hist(A);return sum(sorted(H.values(),reverse=True)[:2])
    def guards(self,threshold,bits,seed=(),seed_only=False):
        """Finite actual observed guard conjunction lattice.
        No-split fields preserve source support (omit redundant
        descendants only as proposal equivalence, not heldout proof).
        Source pair-count ceiling valid for one-role whole graph.
        """
        done=set();S=1<<bits
        def offer(g,A,U):
            k=guard_wire(g)
            if k in done:return None
            done.add(k);fee=role_floor(self.S.old_cp,g)
            if (U-8*fee)*S<=threshold:return None
            return g,A,U
        for g in seed:
            A=self.atoms(g);q=offer(g,A,self.upper(A))
            if q is not None:yield q
        if seed_only:return
        def visit(A,pairs,left):
            g=Guard(pairs)if pairs else None;U=self.upper(A);fee=role_floor(self.S.old_cp,g)
            if (U-8*fee)*S<=threshold:return
            q=offer(g,A,U)
            if q is not None:yield q
            for j,k in enumerate(left):
                D=defaultdict(list)
                for i in A:
                    D[getattr(self.E[i],FIELDS[k])].append(i)
                    self.W.charge(1,self.records+len(A),'actual observed guard partition')
                if len(D)<=1:continue
                work=[]
                for x,V in D.items():
                    Q=tuple(V);f=Guard(pairs+((k,x),));a=self.upper(Q)-8*role_floor(self.S.old_cp,f)
                    if a*S>threshold:work.append((a,f.wire(),x,Q))
                del D
                for _,_,x,Q in sorted(work,key=lambda z:(-z[0],z[1])):
                    yield from visit(Q,pairs+((k,x),),left[j+1:])
        yield from visit(tuple(range(len(self.E))),(),tuple(range(len(FIELDS))))

class Scope:
    """Actual selected one-role schedule, compact global role IDs.
    Trigger at t stages target t+1 in same doc. No target chooses
    the key. Content IDs actual complete capture bytes (interned
    only when content route admitted), previous exists after first
    actual boundary. Doc reset and commit chronology exact.
    """
    def __init__(self,A,g,atoms,W,records,capture_bytes):
        self.A=A;self.g=g;self.S=A.S;self.W=W;self.cap=records;self.capture_cap=capture_bytes
        S=self.S;self.pos=array('Q');self.doc=array('Q');self.atom=array('Q');self.Y=bytearray()
        P,route=A.P.positions(atoms);self.route=route
        for t in P:
            t=int(t);d=bisect_right(S.O,t)-1
            if t+1>=S.O[d+1]:continue
            if 4*(len(self.pos)+1)>records:raise Refused('actual compact role scope record cap')
            k=S.tape.docs[d][t-S.O[d]];self.pos.append(t+1);self.doc.append(d);self.atom.append(A.P.ids[k]);self.Y.append(S.raw[d][t+1-S.O[d]])
            W.charge(1,4*len(self.pos),'actual compact causal role scope')
        self.N=len(self.pos);self.C=None;self.P=None;self.content_bytes=0
        self.fields=tuple(i for i,k in enumerate(FIELDS)if len({getattr(A.E[j],k)for j in atoms})>1)
    @property
    def records(self):return 4*self.N+(0 if self.C is None else 2*self.N)
    def first(self,i):return i==0 or self.doc[i]!=self.doc[i-1]
    def content(self):
        if self.C is not None:return
        if 6*self.N>self.cap:raise Refused('actual combined role content records')
        S=self.S;C=array('Q');P=array('Q');D={};B=0;start=0;prev=0
        for i,(d,t) in enumerate(zip(self.doc,self.pos)):
            if self.first(i):start=S.O[d];prev=0
            wlen=t-start
            if wlen<1:raise ArithmeticError('actual nonempty guard capture')
            S.phys.admit(wlen)
            w=bytes(S.raw[d][start-S.O[d]:t-S.O[d]]);start=t
            q=D.get(w)
            if q is None:
                if B+len(w)>self.capture_cap:raise Refused('actual captured content byte cap')
                q=len(D)+1;D[w]=q;B+=len(w)
            C.append(q);P.append(prev);prev=q
            self.W.charge(wlen+1,4*self.N+len(C)+len(P)+len(D),'actual content capture equality atlas')
        self.C=C;self.P=P;self.content_bytes=B
    def key(self,i,k,previous):
        if previous and self.first(i):return None
        p=None
        if k.content:
            if self.C is None:raise ValueError('actual admitted capture content')
            p=self.P[i]if previous else self.C[i]
            if not p:return None
        E=self.A.E[self.atom[i]];return tuple(getattr(E,FIELDS[j])for j in k.fields),p
    def key_menu(self,content=True):
        # All subsets of actually varying public fields; for same
        # writer/read projection adding a constant field never changes
        # source equality. No arbitrary depth cap. Content optional
        # only by actual resource admission.
        for flag in (False,True)if content else(False,):
            if flag:self.content()
            for n in range(len(self.fields)+1):
                for f in combinations(self.fields,n):yield KeySpec(flag,f)

class Graph:
    """Actual prior-handle head and persistent writer chain. For
    latest each call one parent; all handles uses same linked prefix
    without quadratic materialization until individual parity row."""
    def __init__(self,S,key,wp,rp,all_handles,W,records,reader_key=None):
        self.S=S;self.key=key;self.reader_key=key if reader_key is None else reader_key;self.wp=wp;self.rp=rp;self.all=all_handles;self.W=W;self.cap=records
        self.parent=array('q');self.chain=array('q');self.called=0;D={}
        for i in range(S.N):
            if S.first(i):D.clear()
            qr=S.key(i,self.reader_key,rp);qw=S.key(i,key,wp)
            p=-1 if qr is None else D.get(qr,-1);q=-1 if qw is None else D.get(qw,-1)
            if p>=i or q>=i:raise ArithmeticError('actual prior role causality')
            if S.records+2*(i+1)+len(D)+1>records:raise Refused('actual combined compact role graph records')
            self.parent.append(p);self.chain.append(q);self.called+=p>=0
            if qw is not None:D[qw]=i
            W.charge(1,S.records+2*(i+1)+len(D),'actual prior keyed role graph')
    def rows(self):
        for i,p in enumerate(self.parent):
            if p<0:continue
            A=[(i,1)]
            while p>=0:
                A.append((p,1))
                if not self.all:break
                p=self.chain[p]
                self.W.charge(1,len(A),'actual variable-arity role prefix incidence')
            yield A
    def schedule(self,M,entry_cap=None):
        """Complete actual per-doc Use tuples, without repeated public
        source scans. Consume document at a time; all-handle incidence
        may refuse before counterpart query. Caller can independently
        rebind selected model using owner uses().
        """
        S=self.S;cap=self.cap if entry_cap is None else entry_cap
        if M.old!=S.S.old_cp or len(M.roles)!=1 or M.roles[0].guard!=S.g or len(M.ops)!=1:raise ValueError('actual same one-role schedule')
        R=M.roles[0];C=R.call
        if C is None or C.op!=0:raise ValueError('actual same coupled role call')
        static=not C.selectors;all_handles=False
        if not static:
            if len(C.selectors)!=1 or R.writer is None:raise ValueError('actual same self-addressed role')
            q=C.selectors[0];all_handles=q.all_handles
            if q.fold is not None or q.namespace!=0 or q.key!=self.reader_key or q.previous!=self.rp or R.writer.key!=self.key or R.writer.previous!=self.wp or R.writer.retain_all!=all_handles or all_handles and not self.all:raise ValueError('actual matching graph/selector semantics')
        i=0
        for d in range(len(S.S.O)-1):
            j=i;A=[];entries=0
            while i<S.N and S.doc[i]==d:
                if static:V=Variable(i-j,0,(),M.ops[0],())
                elif self.parent[i]<0:V=Variable(i-j,0,None,None,())
                else:
                    p=self.parent[i];B=[]
                    while p>=j:
                        if entries+len(B)+1>cap:raise Refused('actual variable arity role schedule incidence cap')
                        B.append(p-j)
                        if not all_handles:break
                        p=self.chain[p]
                    V=Variable(i-j,0,(tuple(reversed(B)),),M.ops[0],(None,));entries+=len(B)
                if entries+len(A)+1>cap:raise Refused('actual selected role schedule cap')
                A.append(Use(d,S.pos[i],S.Y[i],V,role_sign(R,S.Y[i])));i+=1
                self.W.charge(1,entries+len(A),'actual compact-selected role Use schedule')
            yield tuple(A)
        if i!=S.N:raise ArithmeticError('actual selected role schedule extent')
    def latest_summary(self,records):
        """Forest incidence row-span even parity on components.
        Observed paired roles r in component contribute max(0,r−1)
        to observable rank. Compute ALL byte-pair bounds at once.
        """
        if self.all:raise ValueError('actual latest forest')
        S=self.S;R=array('Q');size=Counter();same=Counter();cross=Counter()
        for i,p in enumerate(self.parent):
            R.append(i if p<0 else R[p])
            if p>=0:
                size[R[i]]+=1;a=S.Y[i];b=S.Y[p]
                if a==b:same[a]+=1
                else:cross[min(a,b),max(a,b)]+=1
            self.W.charge(1,S.records+2*S.N+len(R)+len(size)+len(same)+len(cross),'actual latest role forest')
        H=defaultdict(Counter);n=0
        for i,r in enumerate(R):
            if r not in size:continue
            y=S.Y[i]
            if y not in H[r]:n+=1
            if S.records+2*S.N+len(R)+len(size)+n>records:raise Refused('actual forest component histogram cap')
            H[r][y]+=1
        N=Counter();C=Counter();J=Counter()
        for h in H.values():
            N.update(h);C.update(h.keys())
            for x in combinations(sorted(h),2):J[x]+=1
            self.W.charge(len(h)*(len(h)+1)//2,S.records+2*S.N+len(R)+len(size)+n+len(J),'actual all-pair forest rank joint support')
        return N,C,J,same,cross

def model(G,pair,theta=F(1,2)):
    S=G.S;R=Role(S.g,pair,F(1),Writer(G.key,G.wp,G.all),
        Call(0,(Selector(0,G.reader_key,G.rp,G.all),)))
    return Model(S.S.old_cp,(R,),(Op.sparse(1,(((0,),theta),)),))
def static_control(G,pair,theta=F(1,2)):
    R=Role(G.S.g,pair,F(1),None,Call(0,()))
    return Model(G.S.S.old_cp,(R,),(Op.sparse(0,(((),theta),)),))

def box_spectrum(G,M,W,bits,records):
    S=G.S;Y=S.Y;R=M.roles[0];D={}
    for i,y in enumerate(Y):
        if y not in R.pair:continue
        d=S.doc[i];j=S.pos[i]-S.S.O[d];p=S.S.interval(d,j)
        a,b=target_query_only_box(R,y,p)
        if a!=0 or b!=0:
            if len(D)>=records:raise Refused('actual no-query role moment cap')
            D[i]=Moment(1,((1,(a,b)),))
        W.charge(1,len(D),'actual target-only neutral role bound')
    return Spectrum(S.N,D)

@dataclass(frozen=True)
class Offer:
    model:object
    static:object
    latest:object # same pair/scope/key stronger matched control, None if already latest
    upper_ticks:int
    meta:dict
    graph:object # private immutable actual compact scope; consume before advancing
    def schedule(self,M=None,entry_cap=None):return self.graph.schedule(self.model if M is None else M,entry_cap)

def proposals(S,postings,W,*,threshold_ticks,cp_cap,graph_records,rank_records,
        histogram_records,capture_bytes,seed_guards=(),seed_only=False,content=True,pair_mode='pareto',status=None,rank_hook=None,atlas=None):
    """Lazy finite actual source proposal grammar. Source true upper
    before counterpart query. Threshold is verified paid bits ticks
    from same old DGR. All positive source proposals still may fail.
    Resource refusal records partial, no unsupported grammar claim.
    """
    if status is None:status=Counter()
    if pair_mode not in ('pareto','all'):raise ValueError('actual finite proposal priority mode')
    if postings is None:postings=AtomPostings(S,W)
    A=GuardAtlas(S,postings,W,histogram_records) if atlas is None else atlas
    if A.S is not S or A.P is not postings or A.W is not W:raise ValueError('actual same atlas')
    scale=1<<S.bits
    try:
        for g,J,U in A.guards(threshold_ticks,S.bits,seed_guards,seed_only):
            status['guards']+=1
            n=sum(A.hist(J).values())
            if 6*n>graph_records:status['scope_deferred']+=1;continue
            try:Q=Scope(A,g,J,W,graph_records,capture_bytes)
            except (Refused,MemoryError):status['scope_deferred']+=1;continue
            H=Counter(Q.Y)
            try:
                for key in Q.key_menu(content):
                    for wp,rp in ((False,False),(False,True),(True,False),(True,True)):
                        for all_handles in (False,True):
                            G=Graph(Q,key,wp,rp,all_handles,W,graph_records)
                            status['graphs']+=1
                            # Exact actual minimum coefficient width
                            # achieved by +/-1/2. Pair fields fixed.
                            T=model(G,(0,1));fee=T.payload_bytes;full=len(S.old_cp)+fee
                            if cp_cap is not None and full>cp_cap or (G.called-8*fee)*scale<=threshold_ticks:
                                status['graph_excluded']+=1;continue
                            F0=None
                            if not all_handles:
                                try:F0=G.latest_summary(graph_records)
                                except (Refused,MemoryError):status['forest_summary_deferred']+=1
                            P=[]
                            for a,b in combinations(range(256),2):
                                r=min(G.called,H[a]+H[b]);priority=0
                                if F0 is not None:
                                    N,C,K,X,Y=F0
                                    r=N[a]+N[b]-C[a]-C[b]+K[a,b]
                                    priority=max(X[a]+X[b],Y[a,b])
                                u0=(r-8*fee)*scale
                                if u0>threshold_ticks:P.append((u0,priority,a,b))
                            W.charge(256*255//2,len(P),'actual all byte-pair structural rank menu')
                            P.sort(key=lambda q:(q[0],q[1],min(H[q[2]],H[q[3]]),-q[2],-q[3]),reverse=True)
                            if pair_mode=='pareto':
                                # Highest structural upper / neutral sign
                                # contrast frontier across each provider;
                                # equal prequery evidence representative.
                                # This is prioritization, NOT all-rate
                                # exclusion of unknown counterpart laws.
                                Z=[];rmax=-1
                                for a0,p0,a,b in P:
                                    if p0>rmax:Z.append((a0,p0,a,b));rmax=p0
                                status['pair_priority_deferred']+=len(P)-len(Z);P=Z
                            for u0,priority,a,b in P:
                                M=model(G,(a,b));U=u0;B=None
                                try:
                                    if rank_hook is None:
                                        V=box_spectrum(G,M,W,S.bits,rank_records)
                                        B=rank_bound(V,G.rows(),W,S.bits,records=rank_records,total_rows=G.called)
                                    else:B=rank_hook(G,M,W,S.bits,rank_records)
                                    if type(B['raw_upper'])is not int or B['bits']!=S.bits:raise ValueError('actual same directed rank bound scale')
                                    U=min(U,B['raw_upper']-8*M.payload_bytes*scale)
                                except (Refused,Unresolved,MemoryError):status['rank_deferred']+=1
                                if U<=threshold_ticks:status['full_graph_excluded']+=1;continue
                                latest=None
                                if all_handles:
                                    R=replace(M.roles[0],writer=Writer(key,wp,False),call=Call(0,(Selector(0,key,rp,False),)))
                                    latest=Model(M.old,(R,),M.ops)
                                status['offered']+=1
                                yield Offer(M,static_control(G,(a,b)),latest,U,dict(guard_bytes=len(guard_wire(g)),
                                    roles=Q.N,calls=G.called,key_bytes=len(key.wire()),all_handles=all_handles,
                                    source_priority=priority,rank=B,route=Q.route),G)
            except (Refused,Unresolved,MemoryError):status['provider_deferred']+=1;continue
    except (Refused,Unresolved,MemoryError):status['generator_deferred']+=1

def monomial_counts(documents,mean_docs,W,bits):
    """Neutral independent posterior expectation of exact actual
    monomials, with repeated handles already parity-reduced by
    Variable.monomials. A missing nonzero mean must not silently be
    treated as zero: caller complete certified means/graph contract.
    """
    n=0;l=h=0;S=1<<bits
    for A,D in zip(documents,mean_docs,strict=True):
        for R in A:
            if any(f is not None for f in R.V.folds):raise ValueError('actual default parity tied monomial, learned Fold needs signed transform')
            T=R.V.monomials(W)
            if not T:continue
            if len(T)!=1:raise ValueError('actual monomial tied learner; full table/mixed Walsh separate')
            P,c=T[0];a=b=F(1)
            if any(not A[v].sign for v in P):
                n+=1;W.charge(len(P)+1,kind='actual exactly zero neutral monomial');continue
            for v in P:
                if v not in D:
                    if A[v].sign:raise Refused('actual nonzero neutral moment missing')
                    x=y=F(0)
                else:x,y=map(F,D[v])
                V=(a*x,a*y,b*x,b*y);a=min(V);b=max(V)
            n+=1;l+=floor(a*S);h+=ceil(b*S)
            W.charge(len(P)+1,kind='actual neutral tied monomial contrast')
    return n,F(l,S),F(h,S)

def jensen(N,d,t,bits):
    """Full all-use source raw lower E_neutral log product, valid
    even overlapping latent arguments. Uses actual sign-directed D.
    Strict |t|<1 gives positive conditional reserve."""
    if not 0<=t<1 or not -N<=d<=N:raise ValueError('actual shared contrast')
    a=(N+d)/2;b=(N-d)/2
    return floor(a*ticks(1+t,bits)[0]+b*ticks(1-t,bits)[0])

def fit_monomial(M,documents,mean_docs,W,bits,field_bits,*,cp_cap=None):
    """Generate true tied coefficient from source Jensen sufficient
    counts. No full graph replay per coefficient. Actual whole CP
    pricing; selected candidate still must independently exact score.
    No finite alternative exclusion from failed Jensen."""
    if len(M.ops)!=1 or M.ops[0].tag!=0 or len(M.ops[0].data)!=1:raise ValueError('actual one tied monomial operation')
    N,D0,D1=monomial_counts(documents,mean_docs,W,bits)
    return fit_from_counts(M,N,D0,D1,W,bits,field_bits,cp_cap=cp_cap)

def fit_from_counts(M,N,D0,D1,W,bits,field_bits,cp_cap=None):
    """Actual complete directed tied monomial expectation counts
    supplied by the bound compact graph or full Use schedule."""
    D0,D1=F(D0),F(D1)
    if len(M.ops)!=1 or M.ops[0].tag!=0 or len(M.ops[0].data)!=1 or type(N)is not int or N<0 or not -N<=D0<=D1<=N or type(field_bits)is not int or field_bits<1:raise ValueError('actual complete tied monomial counts')
    if not N:return ()
    P=M.ops[0].data[0][0];n=M.ops[0].n;R=[];seen=set();E=Edge(F(1),False);w=(field_bits+6)//7
    for s,d in ((1,D0),(-1,-D1)):
        if d<=0:continue
        q=d/N
        for k in range(2,2*w+1):
            for a in range(max(1,k-w),min(w,k-1)+1):
                for t in nearest(cap_for(a,field_bits),cap_for(k-a,field_bits),E,(q,q),W):
                    if s*t in seen:continue
                    seen.add(s*t);Q=replace(M,ops=(Op.sparse(n,((P,s*t),)),));fee=Q.payload_bytes
                    if cp_cap is not None and len(Q.old)+fee>cp_cap:continue
                    z=jensen(N,d,t,bits)-8*fee*(1<<bits);R.append((z,Q))
    return tuple(sorted(R,key=lambda q:(q[0],-q[1].payload_bytes),reverse=True))
