"""Portable variable-arity capture/rewrite operation and weak raw mining.

Input pattern literal anchors surround arbitrary captured byte slots.
Output is a sequence of literal and slot refs (reorder/repeat/delete allowed).
Deterministic lexicographically earliest feasible nonoverlap anchor placement;
no guessed segmentation or hidden prior. Missing pattern => unavailable;
empty output optionally unavailable at direct-arm wrapper. Slot captures are
actual immutable byte values, not a table of future answers.

One-hole source mining: each compatible COMPLETE raw output hypothesis y for
causal donor x yields every one-hole program preserving a common substring.
Physical literal fee derives minimum common length; exact LCP/direct selector.
All groups are weak hypotheses, not labels; executable template all-use
availability/debit and exact raw replay later. Strict-only evidence does not
become a complete inferred output. Finite offered menu, honest caps.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import defaultdict,Counter
from bisect import bisect_left
from time import perf_counter
from reward_transducer_search import Reader,uv,blob,Meter,Refuse

@dataclass(frozen=True)
class Template:
    anchors:tuple
    output_pieces:tuple # (0, literal bytes) or (1, capture index)
    def __post_init__(self):
        A=tuple(map(bytes,self.anchors))
        if not A:raise ValueError('anchors')
        k=len(A)-1;R=[]
        for tag,v in self.output_pieces:
            if tag==0:
                v=bytes(v)
                if not v:continue
                if R and R[-1][0]==0:R[-1]=(0,R[-1][1]+v)
                else:R.append((0,v))
            elif tag==1:
                if type(v)is not int or not 0<=v<k:raise ValueError('capture ref')
                R.append((1,v))
            else:raise ValueError('output piece')
        object.__setattr__(self,'anchors',A);object.__setattr__(self,'output_pieces',tuple(R))
    @property
    def slots(self):return len(self.anchors)-1
    def match(self,x):
        """Backward latest feasible anchors, then forward earliest. Exact
        deterministic policy; if no anchor sequence, unavailable. Empty
        anchors/captures legal. Arbitrary actual input length.
        """
        x=bytes(x);A=self.anchors;k=self.slots;n=len(x)
        if not k:return ()if x==A[0]else None
        if not x.startswith(A[0])or not x.endswith(A[k])or len(A[0])+len(A[k])>n:return None
        last=n-len(A[k]);latest=[0]*(k+1);latest[k]=last
        for j in range(k-1,0,-1):
            a=A[j];right=latest[j+1]
            p=x.rfind(a,0,right)if a else right
            if p<0 or p+len(a)>right:return None
            latest[j]=p
        pos=len(A[0]);R=[]
        for j in range(1,k):
            a=A[j];p=x.find(a,pos,latest[j]+len(a))if a else pos
            if p<pos or p>latest[j]:return None
            R.append(x[pos:p]);pos=p+len(a)
        if pos>last:return None
        R.append(x[pos:last]);return tuple(R)
    def output(self,x):
        R=self.match(x)
        if R is None:return None
        return b''.join(v if tag==0 else R[v]for tag,v in self.output_pieces)
    def wire(self):
        return b'CTR1'+uv(self.slots)+b''.join(blob(x)for x in self.anchors)+uv(len(self.output_pieces))+b''.join(bytes([tag])+(blob(v)if tag==0 else uv(v))for tag,v in self.output_pieces)
    @classmethod
    def read(cls,b):
        R=Reader(b)
        if R.raw(4)!=b'CTR1':raise ValueError('tag')
        A=tuple(R.word()for _ in range(R.uint()+1));P=[]
        for _ in range(R.uint()):
            t=R.raw(1)[0]
            if t not in (0,1):raise ValueError('piece')
            P.append((t,R.word()if t==0 else R.uint()))
        X=cls(A,tuple(P))
        if R.i!=len(R.b)or X.wire()!=bytes(b):raise ValueError('canonical capture program')
        return X

def onehole(x,y,i,j,l):return Template((x[:i],x[i+l:]),((0,y[:j]),(1,0),(0,y[j+l:])))

def proposals(x,y,byte_cap,C):
    """All one-hole templates consistent with actual complete pair x,y,
    within actual CTR1 bytes. Even zero-length common capture allowed.
    Mandatory literal payload |x|+|y|−2l + minimal10 bytes; derive min l.
    Actual fee nonincreasing in l at fixed starts, binary search first fit.
    Choose LCP table vs direct actual start-pair enumeration by named work.
    """
    x=bytes(x);y=bytes(y);n=len(x);m=len(y)
    if byte_cap<10:return
    lo=max(0,(n+m+10-byte_cap+1)//2)
    if lo>min(n,m):return
    if lo:
        idx=defaultdict(list)
        for i in range(n-lo+1):C.charge(lo+1);idx[x[i:i+lo]].append(i)
        pairs=sum(len(idx.get(y[j:j+lo],()))for j in range(m-lo+1))
        def starts():
            for j in range(m-lo+1):
                C.charge(lo+1)
                for i in idx.get(y[j:j+lo],()):yield i,j
    else:
        pairs=(n+1)*(m+1)
        def starts():return product(range(n+1),range(m+1))
    from itertools import product
    cells=(n+1)*(m+1);table=None
    if cells<=C.records and cells<=C.cap-C.work and cells<pairs*max(1,min(n,m)-lo+1):
        C.charge(cells,cells);table=[[0]*(m+1)for _ in range(n+1)]
        for i in reversed(range(n)):
            for j in reversed(range(m)):
                if x[i]==y[j]:table[i][j]=1+table[i+1][j+1]
    for i,j in starts():
        C.charge();d=table[i][j]if table is not None else lo
        if table is None:
            while i+d<n and j+d<m and x[i+d]==y[j+d]:C.charge();d+=1
        if d<lo:continue
        a=lo;b=d
        # Physical fee monotone in common length for fixed literal starts.
        if len(onehole(x,y,i,j,b).wire())>byte_cap:continue
        while a<b:
            C.charge();h=(a+b)//2
            if len(onehole(x,y,i,j,h).wire())<=byte_cap:b=h
            else:a=h+1
        for l in range(a,d+1):
            C.charge();T=onehole(x,y,i,j,l);assert T.output(x)==y and len(T.wire())<=byte_cap
            yield T

class PostingTrie:
    """Sparse actual donor posting lists at prefix nodes, no G² wide bitset.
    Reverse input for suffix. Lists sorted by donor ID insertion order.
    """
    def __init__(self,X,C):
        self.E=[{}];self.post=[[]];records=0
        for j,x in enumerate(X):
            i=0;self.post[i].append(j);records+=1
            for a in x:
                C.charge(1,records+len(self.E))
                if a not in self.E[i]:self.E[i][a]=len(self.E);self.E.append({});self.post.append([])
                i=self.E[i][a];self.post[i].append(j);records+=1
        self.records=records+len(self.E);C.charge(0,self.records)
    def get(self,w):
        i=0
        for a in w:
            if a not in self.E[i]:return ()
            i=self.E[i][a]
        return self.post[i]

def intersection(A,B,C):
    if len(A)>len(B):A,B=B,A
    # Actual named comparison choice; both exact sorted intersection.
    if len(A)*max(1,len(B).bit_length())<len(A)+len(B):
        for a in A:
            C.charge(max(1,len(B).bit_length()));i=bisect_left(B,a)
            if i<len(B)and B[i]==a:yield a
    else:
        i=j=0
        while i<len(A)and j<len(B):
            C.charge();a,b=A[i],B[j]
            if a==b:yield a;i+=1;j+=1
            elif a<b:i+=1
            else:j+=1

@dataclass(frozen=True)
class Evidence:
    key:object # causal group identifier, each key disjoint actual source onsets
    donor:bytes
    output:bytes
    D:F # directed lower insertion derivative for this output at all key uses
    complete:int
    def __post_init__(self):
        object.__setattr__(self,'donor',bytes(self.donor));object.__setattr__(self,'output',bytes(self.output));object.__setattr__(self,'D',F(self.D))
        if not self.output or self.D<0 or self.complete<0:raise ValueError('weak raw evidence')

class Mine:
    """Joint executable template proposal bank from actual raw hypotheses.
    D aggregates only known complete-compatible hypothesis groups (each
    key/output counted once). Missing strict-only/unseen hypotheses can add
    insertion weight; thus D−E lower is conservative directed derivative.
    Positive derivative only proposal, not finite paid gain; negative not
    exclusion. Debit over ALL supplied causal groups where operation active.
    """
    def __init__(self,groups,work,records,seconds=None):
        # groups maps disjoint key -> (actual donor bytes, directed E_hi).
        self.G={k:(bytes(x),F(e))for k,(x,e)in groups.items()};self.C=Meter(work,records,seconds)
        if any(e<0 for x,e in self.G.values()):raise ValueError('debit')
        H=defaultdict(F)
        for x,e in self.G.values():H[x]+=e
        self.X=tuple(sorted(H));self.E=tuple(H[x]for x in self.X);self.pref=PostingTrie(self.X,self.C);self.suf=PostingTrie(tuple(x[::-1]for x in self.X),self.C);self.C.charge(0,self.pref.records+self.suf.records)
    def debit(self,T,changed_only=True):
        if T.slots!=1:
            # General pattern exact fallback (multi-anchor matching).
            I=range(len(self.X))
        else:I=intersection(self.pref.get(T.anchors[0]),self.suf.get(T.anchors[-1][::-1]),self.C)
        q=F(0);n=0
        for i in I:
            self.C.charge();x=self.X[i];y=T.output(x)
            if y and (not changed_only or y!=x):q+=self.E[i];n+=1
        return q,n
    def fit(self,evidence,byte_cap,changed_only=True):
        # Stream source evidence and materialize exact E only when D/bytes
        # (optimistic E>=0) can change the current derivative-density winner.
        # Deferred candidates are NOT architecture/raw exclusions; a later
        # source occurrence can increase D and wake them. On cap retain
        # already evaluated concrete templates, not an empty postpass.
        C=self.C;R={};seen=set();complete=False;meta=Counter();pending=None;best=None
        try:
            for z in evidence:
                if z.key not in self.G or self.G[z.key][0]!=z.donor:raise ValueError('immutable donor binding')
                if not z.complete:meta['strict_only_deferred']+=1;continue
                if changed_only and z.donor==z.output:continue
                key=z.key,z.output
                if key in seen:raise ValueError('duplicate group/output evidence')
                seen.add(key);pending=z
                for T in proposals(z.donor,z.output,byte_cap,C):
                    if T not in R:C.charge(0,len(R)+len(seen)+1);R[T]=[F(0),0,None,0,len(T.wire())]
                    Q=R[T];Q[0]+=z.D;Q[1]+=1;meta['template_occurrences']+=1
                    if Q[2]is None and (best is None or Q[0]/Q[4]>best):
                        Q[2],Q[3]=self.debit(T,changed_only);meta['exact_debit_queries']+=1
                    if Q[2]is not None:
                        v=(Q[0]-Q[2])/Q[4]
                        if best is None or v>best:best=v
                pending=None;meta['evidence_groups']+=1
            complete=True
        except Refuse:pass
        out=[];unscored=0
        for T,(d,k,e,n,b)in R.items():
            if e is None:unscored+=1;continue
            out.append(dict(template=T,bytes=b,D=d,E=e,residual=d-e,support_groups=k,available_donors=n))
        out.sort(key=lambda z:(-z['residual']/z['bytes'],-z['support_groups'],z['template'].wire()))
        rank_cert=complete and (best is None or all(e is not None or d/b<=best for d,k,e,n,b in R.values()))
        return dict(offers=tuple(out),generation_complete=complete,debit_complete=unscored==0,accumulated_derivative_density_rank_certified=rank_cert,unique_templates=len(R),debit_deferred=unscored,stats=dict(meta),work=C.work,peak_named=C.peak,scope='complete observed one-hole compatible templates only; no global raw/architecture exclusion')
