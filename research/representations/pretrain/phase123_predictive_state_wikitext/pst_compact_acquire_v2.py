"""Memory-safe neutral PST1 one-clone acquisition specialization.

Same actual offered single-guard/row/map family as PST acquire on a
neutral one-state incumbent, except optional group budget refusal is
explicitly partial. Fixed maps all identity. At each selected trigger,
the new two-state map acts AFTER that byte. Clone exposure is either
all events after first trigger (absorbing) or odd trigger parity
(toggle); other maps never enter clone. No O(N) Python interval/
Block/position objects, packed postings and streaming ranges. Actual
PST Row/Model/line_neighbors/ticks/full Tape.score authority unchanged.
Nonneutral/general architecture uses existing acquire.
"""
from array import array
from collections import Counter,defaultdict
from bisect import bisect_left,bisect_right
from heapq import merge
from fractions import Fraction as F
from itertools import chain
import sys,resource,os
from predictive_state_operations import (Model,Row,Work,Refused,acquire,source_ceiling,Row,
    line_neighbors,width_caps_for_row,ticks,row_menu,exposures,row_gain)
from reward_transducer_search import uv,blob
from pst_guard_forest_v2 import Forest,tail_bytes,lift_prefix_floor

def as_admit(payload):
    soft,_=resource.getrlimit(resource.RLIMIT_AS)
    if soft==resource.RLIM_INFINITY:return True
    try:
        with open('/proc/self/statm','r')as f:used=int(f.read().split()[0])*os.sysconf('SC_PAGE_SIZE')
    except (OSError,ValueError):return True # actual RLIMIT remains authoritative
    return payload<=max(0,soft-used)

def code_for(n):
    for c,w in (('B',8),('H',16),('I',32),('Q',64)):
        if array(c).itemsize*8==w and n<(1<<w):return c
    raise Refused('packed source index exceeds uint64 extent')

class Zeros:
    def __init__(self,n):self.n=n
    def __len__(self):return self.n
    def __getitem__(self,i):
        if not 0<=i<self.n:raise IndexError
        return 0

class FirstView:
    """One lazy doc-first view of actual sorted global atom positions."""
    def __init__(self,P,O,C,i):self.P=P;self.O=O;self.C=C;self.i=i
    def items(self):
        i=0;P=self.P;O=self.O;n=0
        while i<len(P):
            p=P[i];d=bisect_right(O,p)-1;n+=1;yield d,p-O[d]
            i=bisect_left(P,O[d+1],i+1)
        self.C[self.i]=n
    def __len__(self):return self.C[self.i] or sum(1 for _ in self.items())
    def __bool__(self):return bool(self.P)

class FirstMap:
    def __init__(self,bank,M):
        self.bank=bank;self.D={M.key(*k):i for i,k in enumerate(bank.atoms)};self.C=array(code_for(len(bank.O)),[0])*len(bank.atoms)
    def __len__(self):return len(self.D)
    def __getitem__(self,k):return FirstView(self.bank.post[self.D[k]],self.bank.O,self.C,self.D[k])
    def items(self):
        for k,i in self.D.items():yield k,FirstView(self.bank.post[i],self.bank.O,self.C,i)

class Postings:
    def __init__(self,tape,W,external):
        self.T=tape;self.W=W;self.ext=external;self.atoms=tuple(tape.P);self.ids={k:i for i,k in enumerate(self.atoms)}
        c=code_for(max(0,tape.N-1));self.post=[array(c)for _ in self.atoms];O=[0];n=0
        W.charge(0,external+3*len(self.atoms)+tape.N,'packed_postings_preflight')
        for D in tape.docs:
            for k in D:
                W.charge(1,external+3*len(self.atoms)+n,'packed_source_postings')
                self.post[self.ids[k]].append(n);n+=1
            O.append(n)
        if n!=tape.N:raise ValueError('actual tape extent')
        self.O=tuple(O);self.records=tape.N+3*len(self.atoms)+len(O)
        self.bytes=sum(sys.getsizeof(x)for x in self.post)
        self.count_code=code_for(tape.N);self.index_code=code_for(max(0,len(self.atoms)-1))
    def first(self,M):return FirstMap(self,M)
    def selected(self,F,keys):
        A=tuple(F.D[k]for k in keys);return A
    def positions(self,A):
        """Actual sorted trigger iterator, no materialized union or
        per-document interval triples. Select implicit all, dense
        source scan or packed posting merge from actual named counts."""
        W=self.W;N=self.T.N;m=len(A);n=sum(len(self.post[i])for i in A)
        if m==len(self.atoms):return range(N),'implicit all positions'
        cost=n*max(1,m.bit_length())+m
        if cost<=N:
            W.charge(cost,kind='packed_trigger_merge')
            return merge(*(self.post[i]for i in A)),'packed posting merge'
        S=set(A)
        def dense():
            p=0
            for D in self.T.docs:
                for k in D:
                    W.charge(1,kind='dense_trigger_membership')
                    if self.ids[k]in S:yield p
                    p+=1
        return dense(),'dense trigger scan'
    def histogram(self,d,a,b):
        # No slicing CompactDoc (which would materialize tuples).
        D=self.T.docs[d];H=Counter();self.W.charge(b-a,kind='stream_clone_interval')
        for i in range(a,b):H[D[i]]+=1
        return H

class ByteView:
    def __init__(self,H,y):self.H=H;self.y=y
    def items(self):return ((k,n)for k,n in self.H.items()if k[1]==self.y)
    def __bool__(self):return True

class PackedHist:
    """Dense counter with packed active IDs, no Python dict per group
    ×atom. Exact payload measured; named admission before allocation."""
    def __init__(self,B):
        self.B=B;self.C=array(B.count_code,[0])*len(B.atoms);self.I=array(B.index_code)
    def update(self,H):
        for k,n in H.items():
            i=self.B.ids[k]
            if not self.C[i]:self.I.append(i)
            self.C[i]+=n
    def items(self):return ((self.B.atoms[i],int(self.C[i]))for i in self.I)
    def __bool__(self):return bool(self.I)
    @property
    def records(self):return len(self.C)+len(self.I)
    @property
    def bytes(self):return sys.getsizeof(self.C)+sys.getsizeof(self.I)

def top_direction(H,P,W):
    N=sum(H.values());G=defaultdict(F)
    for (l,y),n in H.items():W.charge(1,kind='stream_clone_direction');G[y]+=F(n)/P[l,y]
    if not G:return None
    y=min(G,key=lambda y:(-G[y],y));return y if G[y]>N else None


def orbit_exposures(B,A,external):
    """Stream original ClonePlan.total/groups, plus exact toggle
    exposure. At neutral fixed identity, each interval j has clone
    state iff absorbing j>0 or toggle odd j. Trigger byte included
    before its transition. Same original per-interval top vertex."""
    P=B.T.P;W=B.W;total=Counter();toggle=Counter();groups={};partial=False;grecords=0;nint=0
    pos,route=B.positions(A)
    if len(A)==len(B.atoms):
        # Every interval exactly one byte; top positive direction is
        # its observed byte (strict positive byte base gives p<1).
        for D in B.T.docs:
            for i,k in enumerate(D):
                W.charge(1,external+len(total)+len(toggle),'implicit_trigger_exposure')
                if not i:continue
                total[k]+=1
                if i&1:toggle[k]+=1
                nint+=1
        Y=sorted({k[1]for k in total if P[k]<1})
        # If p=1, that singleton has no positive direction. Actual
        # frozen positive 256-byte base implies every p<1.
        if any(P[k]==1 for k in total):
            return total,toggle,{},True,route,nint,0
        return total,toggle,{y:ByteView(total,y)for y in Y},False,route,nint,0
    it=iter(pos);p=next(it,None)
    def add(d,a,b,j):
        nonlocal partial,grecords,nint
        if j==0 or a==b:return
        H=B.histogram(d,a,b);nint+=1;total.update(H)
        if j&1:toggle.update(H)
        W.charge(0,external+len(total)+len(toggle)+len(H)+grecords,'stream_clone_retained')
        if partial:return
        y=top_direction(H,P,W)
        if y is None:return
        old=groups.get(y);extra=(len(B.atoms)if old is None else 0)+len(H)
        if external+len(total)+len(toggle)+len(H)+grecords+extra>W.rc or old is None and not as_admit(len(B.atoms)*(array(B.count_code).itemsize+array(B.index_code).itemsize)+2*sys.getsizeof(array(B.count_code))):
            groups.clear();grecords=0;partial=True;return
        try:
            if old is None:old=PackedHist(B);groups[y]=old;prev=0
            else:prev=old.records
            old.update(H);grecords+=old.records-prev
        except MemoryError:
            groups.clear();grecords=0;partial=True
            W.stats['packed_group_allocation_refusal']+=1
    for d,D in enumerate(B.T.docs):
        a=B.O[d];b=B.O[d+1];prev=0;j=0
        while p is not None and p<b:
            if p<a:raise AssertionError('ordered actual trigger')
            q=p-a+1;add(d,prev,q,j);prev=q;j+=1;p=next(it,None)
        add(d,prev,len(D),j)
    if p is not None:raise AssertionError('actual trigger extent')
    return total,toggle,groups,partial,route,nint,sum(g.bytes for g in groups.values())

class Exposure:
    """Exact neutral base vertex derivative and actual score grouping by
    (byte, exact base p). For any extra-byte vertex, every unmatched
    observation contributes the SAME log(1−alpha) and derivative.
    Existing line_neighbors on compressed exposure gives same offers."""
    def __init__(self,H,P,W):
        self.N=0;self.by=defaultdict(Counter);self.count=Counter()
        for (l,y),n in H.items():
            W.charge(1,kind='compact_row_exposure');p=P[l,y];self.by[y][p]+=n;self.count[y]+=n;self.N+=n
    def directions(self,W):
        G=[]
        for y,H in self.by.items():
            W.charge(len(H),kind='compact_positive_vertex');z=sum((F(n)/p for p,n in H.items()),F(0))-self.N
            if z>0:G.append((y,z))
        return tuple(sorted(G,key=lambda z:(-z[1],z[0])))
    def offers(self,caps,bits,W,row_cap):
        r=Row();yield r
        G=self.directions(W)
        if not G:return
        A={}
        for y,_ in G:
            J=tuple((y,n,p,p)for p,n in self.by[y].items());z=self.N-self.count[y]
            # Derivative of an unmatched row equals −1/(1−alpha)
            # for any old positive q; synthetic aggregate used ONLY
            # for original line_neighbors, never raw score.
            if z:J+=(((y+1)%256,z,F(1),F(1)),)
            A[y]=J
        seen={r};D=width_caps_for_row(r,row_cap,W,self.N)if caps is None else iter(caps)
        for cap in D:
            for y,_ in G:
                for a in line_neighbors(A[y],y,cap,W):
                    q=r.vertex(y,a)
                    if q in seen or row_cap is not None and len(q.wire())>row_cap:continue
                    W.charge(1,kind='compact_actual_row_offer');seen.add(q);yield q
    def score(self,row,bits,W):
        E=dict(row.extra);z=row.total;lo=hi=0;n=self.N-sum(self.count[y]for y in E)
        if n:
            W.charge(1,kind='compact_unmatched_row_score');a,b=ticks(F(row.base,z),bits);lo+=n*a;hi+=n*b
        for y,v in E.items():
            for p,n in self.by.get(y,{}).items():
                W.charge(1,kind='compact_matched_row_score');a,b=ticks((row.base+F(v)/p)/z,bits);lo+=n*a;hi+=n*b
        return lo,hi

def acquire_compact(tape,incumbent,work,denominator_caps=None,cp_cap=None,progress=None):
    """Drop-in acquire. Only mathematical neutral identity skeleton
    selects streaming orbit route; actual nonneutral fallback original.
    Exact finite offered source score, no global architecture optimum."""
    if not incumbent.neutral():return acquire(tape,incumbent,work,denominator_caps,cp_cap,progress)
    caps=None if denominator_caps is None else tuple(sorted(set(denominator_caps)))
    if caps is not None and(not caps or any(type(x)is not int or x<1 for x in caps)):raise ValueError('actual denominator caps')
    bits=(8*max(1,tape.N)).bit_length()+8;scale=1<<bits;cp=incumbent.wire(work)
    if cp_cap is not None and cp_cap<len(cp):raise Refused('incumbent physical cap')
    best=0;winner=None;tele=Counter();info={};upper=None;ceil=None;cap=cp_cap;status='compact neutral one-clone source offers; wider joint structural menu unresolved'
    def paid(N,lo,hi):
        z=N.wire(work);fee=8*scale*(len(z)-len(cp))
        if len(z)>cap:return None
        return (lo-fee,hi-fee,z,lo,hi,fee)
    def verify(v,scope):
        nonlocal best,winner
        if v is None or v[0]<=best:return
        L,U,z,lo,hi,fee=v;M=Model.read(z);a,b=tape.score(incumbent,M,bits,work)
        if(a,b)!=(lo,hi):raise AssertionError('compact exact orbit ticks must equal full replay')
        best=L;winner=M;tele['strict_incumbents']+=1
        if progress:progress(M,dict(scope=scope,raw_lo=a,raw_hi=b,fee=fee,paid_lo=best,bits=bits,_wire=z))
    try:
        # Constant zero trace for actual neutral one-state old model.
        ceil,U=source_ceiling(tape,incumbent,bits,work,tuple(Zeros(len(D))for D in tape.docs))
        cap=len(cp)+max(0,ceil-1)//(8*scale) if cp_cap is None else min(cp_cap,len(cp)+max(0,ceil-1)//(8*scale))
        ext=tape.N+len(tape.P)+sum(map(len,U))
        B=Postings(tape,work,ext);info['posting_bytes']=B.bytes;info['posting_records']=B.records
        # Same two physical public key orders as original neutral acquire.
        for mode in (0,1):
            M=Model(incumbent.base,mode=mode);F0=B.first(M);external=ext+B.records+2*len(F0)
            G=Forest(M,F0,U,work,external);info['forest_'+str(mode)]=G.stats()
            skel=M.clone(0);pref=lift_prefix_floor(M,1,work)
            for rawU,g,j,lower in G.single_offers(cp,bits,best,1,pref,cap):
                if rawU-8*scale*(lower-len(cp))<=best:continue
                tele['guard_offers']+=1
                A=B.selected(F0,G.keys(j))
                H,Z,groups,partial,route,nint,payload=orbit_exposures(B,A,external+G.records+len(A))
                tele['intervals_streamed']+=nint;tele['route_'+route]+=1
                if partial:tele['optional_group_partial']+=1;status='resource partial optional row groups; additional original menu unresolved'
                info['peak_group_payload_bytes']=max(info.get('peak_group_payload_bytes',0),payload)
                E=Exposure(H,tape.P,work);J=Exposure(Z,tape.P,work)
                row_cap=max(0,cap-(skel.lower_size((g,),work)-len(Row().wire())))
                seen=set();pending=None
                # Original total and top-direction exposure groups. No
                # per-interval score or all-map table. Old row emits
                # base, clone map orbit exact for set/toggle.
                for h in chain((H,), (groups[y]for y in sorted(groups))):
                    if not h:continue
                    X=E if h is H else Exposure(h,tape.P,work)
                    for row in X.offers(caps,bits,work,row_cap):
                        if row in seen:continue
                        seen.add(row);tele['row_offers']+=1
                        if row==Row():continue # no raw gain, added CP
                        for f,Y in (((1,1),E),((1,0),J)):
                            a,b=Y.score(row,bits,work);N=skel.row(1,row).bind((g,),f);q=paid(N,a,b);tele['map_offers']+=1
                            if q and q[0]>best and(pending is None or q[0]>pending[0]):
                                pending=q
                                # First actual verified progress before
                                # remaining unbounded proposal work.
                                if winner is None:verify(pending,'compact neutral orbit');pending=None
                verify(pending,'compact neutral orbit')
            del G,F0
        # Original direct existing-row chain, strongest unchanged source
        # control. Compact postings already provide exact all-atom H.
        H=Counter({k:len(B.post[i])for i,k in enumerate(B.atoms)})
        M=incumbent;r=M.rows[0];fixed=len(M.prefix(work))+tail_bytes(M)-len(r.wire());row_cap=max(0,cap-fixed)
        A=exposures(H,tape.P,r,work);pending=None
        for row in row_menu(H,tape.P,r,caps,bits,work,row_cap,chain=True):
            if row==r:continue
            lo,hi=row_gain(A,row,bits=bits,work=work);q=paid(M.row(0,row),lo,hi)
            if q and q[0]>best and(pending is None or q[0]>pending[0]):pending=q
        verify(pending,'compact direct row')
    except (Refused,MemoryError)as e:status='resource partial: '+str(e)
    return winner,dict(scope='neutral one-clone single-guard compact specialization; joint/wider unresolved',status=status,
        paid_lower=best,bits=bits,cp_cap=cap,raw_ceiling=ceil,global_paid_upper=None if ceil is None else ceil+8*len(cp)*scale,
        finite_offered_residual_upper=upper,work=work.n,peak_named=work.peak,stats=dict(tele),work_by_kind=dict(work.stats),compact=info,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
