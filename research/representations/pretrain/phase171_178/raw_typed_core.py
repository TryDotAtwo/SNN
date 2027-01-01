"""Source-born reversible cross-role capture identity maps.
Only raw source/query fields, never answer, labels, ontology or
metadata. Any finite role-specific affix bank is executable. Actual
within-frame lossless copy-code evidence proposes shared cores; it
does NOT identify semantic equality or bound answer gain.
"""
from dataclasses import dataclass
from collections import defaultdict,Counter
from bisect import bisect_left
from causal_native_package import u,blob,Reader as Code,finish,index
from predictive_state_operations import Refused

@dataclass(frozen=True)
class CoreRule:
    role:tuple # (field 0 source/1 query, actual template ID, slot ID)
    pre:bytes
    post:bytes
    def __post_init__(self):
        q=tuple(self.role)
        if len(q)!=3 or any(type(v)is not int or v<0 for v in q)or q[0]>1 or type(self.pre)is not bytes or type(self.post)is not bytes or not(self.pre or self.post):
            raise ValueError('actual nonidentity reversible capture rule')
        object.__setattr__(self,'role',q)
    def wire(self):return u(2*self.role[1]+self.role[0])+u(self.role[2])+blob(self.pre)+blob(self.post)
    def core(self,w):
        p=len(self.pre);s=len(self.post)
        if len(w)<=p+s or not w.startswith(self.pre)or not w.endswith(self.post):return None
        return w[p:len(w)-s]
    def restore(self,c):return self.pre+c+self.post

class CoreBank:
    def __init__(self,rules=()):
        A=tuple(rules)
        if any(not isinstance(x,CoreRule)for x in A):raise ValueError('actual reversible core bank')
        D=defaultdict(list)
        for x in set(A):D[x.role].append(x)
        # Specific match first; deterministic canonical tie.
        self.D={k:tuple(sorted(v,key=lambda x:(-len(x.pre)-len(x.post),x.wire())))for k,v in sorted(D.items())}
        self.rules=tuple(x for A in self.D.values()for x in A)
    def __bool__(self):return bool(self.rules)
    @property
    def records(self):return sum(4+len(x.pre)+len(x.post)for x in self.rules)
    def validate(self,G):
        for x in self.rules:
            q,i,j=x.role
            T=G.templates[index(i,len(G.templates))]
            if T.namespaces[index(j,len(T.namespaces))]is None:raise ValueError('actual public identity capture role')
        return self
    def apply(self,role,w):
        if type(w)is not bytes:raise ValueError('actual raw capture')
        for i,x in enumerate(self.D.get(tuple(role),()),1):
            c=x.core(w)
            if c is not None:return i,c
        return 0,w
    def core(self,role,w):return self.apply(role,w)[1]
    def restore(self,role,i,c):
        A=self.D.get(tuple(role),())
        if not 0<=i<=len(A):raise ValueError('actual reversible core rule reference')
        w=c if not i else A[i-1].restore(c)
        if self.apply(role,w)!=(i,c):raise ValueError('actual deterministic capture-map inverse')
        return w
    def wire(self):
        z=u(len(self.D))
        for (q,i,j),A in self.D.items():
            z+=u(2*i+q)+u(j)+u(len(A))+b''.join(blob(x.pre)+blob(x.post)for x in A)
        return z
    @classmethod
    def read(cls,R):
        A=[]
        for _ in range(R.uint()):
            i,q=divmod(R.uint(),2);j=R.uint()
            A.extend(CoreRule((q,i,j),R.blob(),R.blob())for _ in range(R.uint()))
        return cls(A)
    @classmethod
    def body(cls,w):
        R=Code(w);X=cls.read(R);finish(R,X.wire());return X
    def pack(self):return b'RCM1'+self.wire()
    @classmethod
    def unpack(cls,w):
        R=Code(w)
        if R.raw(4)!=b'RCM1':raise ValueError('actual reversible core bank CP')
        X=cls.read(R);finish(R,X.pack());return X
    def union(self,*other):return CoreBank(self.rules+tuple(x for M in other for x in M.rules))

@dataclass(frozen=True)
class Capture:
    role:tuple
    space:object
    raw:bytes

class InputTape:
    """Immutable actual input-only captures, same Grammar.parse
    and exact raw field blocks. Retain only actual parsed blocks.
    No target read. Frame-local copy donor reset, no cross-frame
    state or source IDs in deployed identity function.
    """
    def __init__(self,G,fields,W,records):
        self.G=G;A=[];D=defaultdict(list);used=0;literal=0;work=[];counts=[]
        for s,q in fields:
            B=[];roles=set();C0=Counter();work0=0
            for flag,w in enumerate((s,q)):
                C=[]
                for b,d in G.blocks(w,bool(flag)):
                    i,V=G.parse(b);T=G.templates[i];X=tuple(Capture((flag,i,j),ns,v)for j,(ns,v)in enumerate(zip(T.namespaces,V)))
                    C.append((i,d,X));roles.update(x.role for x in X if x.space is not None and x.raw);C0.update(x.role for x in X);work0+=sum(1+len(x.raw)for x in X)
                    used+=3+sum(5+len(x.raw)for x in X)
                    if used>records:raise Refused('actual reversible capture tape records')
                    W.charge(1+len(b)+len(G.templates)*(len(b)+1),used,'actual input capture roles')
                B.append(tuple(C));literal+=len(u(len(C)))+sum(len(u(i))+len(u(d))+sum(len(blob(x.raw))for x in X)for i,d,X in C)
            for r in roles:D[r].append(len(A));used+=2
            if used>records:raise Refused('actual capture occurrence postings')
            A.append(tuple(B));work.append(work0);counts.append(tuple(C0.items()));used+=1+3*len(C0)
            if used>records:raise Refused('actual capture frame work profile')
        self.frames=tuple(A);self.postings={k:tuple(v)for k,v in D.items()};self.records=used;self.literal=literal;self.N=len(A);self.work=tuple(work);self.counts=tuple(counts)
    def captures(self,i,flag):
        return tuple(x for j,d,A in self.frames[i][flag]for x in A)
    def estimate(self,i,lengths):return self.work[i]+sum(n*lengths.get(r,0)for r,n in self.counts[i])
    def encode(self,i,M,write=False,stable=False):
        # Encode actual raw input, not graph labels. A literal has
        # even length code; an odd code references an earlier capture
        # of same namespace and mapped core, then actual target rule.
        # A direct raw-code comparator remains available globally.
        A=self.frames[index(i,self.N)];last={};source=set();D=[];count=0;links=0;copies=0;out=[];work=0
        def emit(w):
            nonlocal count
            count+=len(w)
            if write:out.append(w)
        for flag,C in enumerate(A):
            emit(u(len(C)))
            for j,d,X in C:
                emit(u(j))
                for x in X:
                    r,c=M.apply(x.role,x.raw);k=(x.space,c);has=x.space is not None and bool(c)
                    l=u(2*len(x.raw))+x.raw;z=l
                    if has:
                        if flag and k in source:links+=1
                        if k in last:
                            # Stable copy tags leave every identity
                            # restore unchanged when a new unmatched
                            # role rule is added. Old code remains a
                            # stronger possible no-map comparator.
                            if stable:t=u(4*last[k]+(3 if r else 1))+(u(r)if r else b'')
                            else:t=u(2*last[k]+1)+(u(r)if x.role in M.D else b'')
                            if (len(t),t)<(len(z),z):z=t;copies+=1
                        # earliest donor is shortest ULEB (and
                        # canonical for the otherwise equal cost).
                        if k not in last:last[k]=len(D)
                        if not flag:source.add(k)
                    emit(z);D.append(k if has else None);work+=1+len(x.raw)+sum(len(a.pre)+len(a.post)+1 for a in M.D.get(x.role,()))
                emit(u(d))
        return (b''.join(out)if write else count),links,copies,work
    def decode(self,w,M,stable=False):
        R=Code(w);D=[];A=[]
        for flag in (0,1):
            B=[];n=R.uint();dels=self.G.query_delims if flag else self.G.source_delims
            if not n:raise ValueError('actual external raw field blocks')
            for j in range(n):
                i=index(R.uint(),len(self.G.templates));T=self.G.templates[i];V=[]
                for a,ns in enumerate(T.namespaces):
                    role=(flag,i,a);k,t=divmod(R.uint(),2)
                    if not t:z=R.raw(k)
                    else:
                        if stable:
                            k,tag=divmod(k,2);r=R.uint()if tag else 0
                            if tag and not r:raise ValueError('actual mapped reference rule')
                        else:r=R.uint()if role in M.D else 0
                        old=D[index(k,len(D))]
                        if old is None or old[0]!=ns:raise ValueError('actual preceding mapped donor')
                        z=M.restore(role,r,old[1])
                    c=M.core(role,z);D.append((ns,c)if ns is not None and c else None);V.append(z)
                B.append(T.expand(V));d=R.uint()
                if j+1==n:
                    if d:raise ValueError('actual raw field end')
                else:B.append(self.G.tok.words[dels[index(d-1,len(dels))]])
            A.append(b''.join(B))
        if R.i!=len(R.z):raise ValueError('actual trailing capture code')
        return tuple(A)
    def raw(self,i):
        # Exact field reconstruction from the original parsed tape.
        A=[]
        for flag,C in enumerate(self.frames[i]):
            dels=self.G.query_delims if flag else self.G.source_delims;B=[]
            for j,d,X in C:
                B.append(self.G.templates[j].expand(tuple(x.raw for x in X)))
                if d:B.append(self.G.tok.words[dels[d-1]])
            A.append(b''.join(B))
        return tuple(A)
    def whole(self,M,W,records,verify=False,stable=False):
        M.validate(self.G);L=C=R=0;P=[]
        for i in range(self.N):
            z,a,b,n=self.encode(i,M,verify,stable);v=len(z)if verify else z
            if verify and self.decode(z,M,stable)!=self.raw(i):raise ArithmeticError('actual input-only reversible copy roundtrip')
            P.append((v,a,b));L+=v;C+=a;R+=b
            if self.records+3*len(P)+M.records>records:raise Refused('actual reversible input score records')
            W.charge(n,self.records+3*len(P)+M.records,'actual complete input-only map score')
        return tuple(P),L,C,R

def maximal_runs(a,b):
    # Every maximal nonempty exact equality run on every diagonal.
    # O(number of equal byte pairs + total maximal run lengths)
    # = O(len(a)*len(b)); no chosen word/character class.
    D=defaultdict(list)
    for j,c in enumerate(b):D[c].append(j)
    for i,c in enumerate(a):
        for j in D.get(c,()):
            if i and j and a[i-1]==b[j-1]:continue
            n=1
            while i+n<len(a)and j+n<len(b)and a[i+n]==b[j+n]:n+=1
            yield i,j,n

def prefix_end(p):
    for i in range(len(p)-1,-1,-1):
        if p[i]<255:return p[:i]+bytes((p[i]+1,))
    return None

class RuleFootprints:
    """Actual role/raw occurrence index. Prefix range then suffix
    check; no guessed candidate match. Direct exact frame scan
    stays available if the observed index does not fit named cap.
    Raw strings reference existing tape storage, no copied payload.
    """
    def __init__(self,T,W,records,extra):
        self.T=T;self.rows={};self.records=0;self.route='direct'
        occ=sum(n for A in T.counts for r,n in A)
        # At most one new raw-key record and one frame posting per
        # actual capture occurrence. Conservative logical references.
        forecast=5*occ+2*len(T.postings)
        if T.records+extra+forecast>records or occ>max(0,W.cap-W.n):return
        W.charge(occ,T.records+extra+forecast,'actual role/raw occurrence index')
        D={}
        for i in range(T.N):
            for flag in (0,1):
                for x in T.captures(i,flag):
                    if x.space is None or not x.raw:continue
                    A=D.setdefault(x.role,{});B=A.setdefault(x.raw,[])
                    if not B or B[-1]!=i:B.append(i)
        for k,A in D.items():
            K=tuple(sorted(A));self.rows[k]=(K,tuple(tuple(A[w])for w in K))
            self.records+=2+3*len(K)+sum(len(A[w])for w in K)
        if T.records+extra+self.records>records:raise ArithmeticError('actual role/raw index forecast')
        self.route='sorted-role-prefix'
    def add(self,x,I,W,records,extra):
        T=self.T;n=T.records+self.records+extra
        if self.route=='sorted-role-prefix':
            A=self.rows.get(x.role)
            if A is None:return
            K,P=A;lo=bisect_left(K,x.pre);q=prefix_end(x.pre);hi=len(K)if q is None else bisect_left(K,q)
            for j in range(lo,hi):
                w=K[j]
                if x.core(w)is not None:
                    I.update(P[j]);work=1+len(P[j])+len(x.pre)+len(x.post)
                else:work=1+len(x.pre)+len(x.post)
                if n+len(I)>records:raise Refused('actual affected rule matching frame set')
                W.charge(work,n+len(I),'actual reversible rule matching')
        else:
            for i in T.postings.get(x.role,()):
                A=T.captures(i,x.role[0]);hit=any(y.role==x.role and x.core(y.raw)is not None for y in A)
                if hit:I.add(i)
                if n+len(I)>records:raise Refused('actual affected rule matching frame set')
                W.charge(1+len(A)*(1+len(x.pre)+len(x.post)),n+len(I),'direct actual reversible rule matching')

def seed_offers(T,W,records,cp_cap=None,extra=0):
    """Compact exact support ledger: one canonical rule-bank BYTE
    key plus counts per distinct seed. Never retain expanded rule
    objects or duplicate literal wrappers across its own key.
    Actual co-occurring maximal spans, no chosen lexical trim.
    Counts distinct actual query capture occurrences in completed
    scanned input prefix. Partial generation explicitly reported.
    """
    D={};used=0;reason=None;probes=0;matches=0;too_large=0
    try:
        for d in range(T.N):
            A=T.captures(d,0);B=T.captures(d,1)
            for y in B:
                if y.space is None or not y.raw:continue
                H=set()
                for x in A:
                    if x.space!=y.space or not x.raw:continue
                    probes+=1;W.charge(len(x.raw)*len(y.raw)+1,T.records+extra+used+len(H),'actual paired raw maximal-span offer')
                    for i,j,n in maximal_runs(x.raw,y.raw):
                        p=x.raw[:i];s=x.raw[i+n:];q=y.raw[:j];r=y.raw[j+n:];Q=[]
                        if p or s:Q.append(CoreRule(x.role,p,s))
                        if q or r:Q.append(CoreRule(y.role,q,r))
                        if not Q:continue
                        k=CoreBank(Q).wire()
                        if cp_cap is not None and len(k)>cp_cap:too_large+=1;continue
                        if k not in D:
                            add=len(k)+4
                            if T.records+extra+used+add+len(H)+1>records:raise Refused('actual packed core proposal keys')
                            used+=add;D[k]=(0,0)
                        H.add(k);matches+=1
                        if T.records+extra+used+len(H)>records:raise Refused('actual per-query shared core offer records')
                for k in H:
                    n,v=D[k];D[k]=n+1,v+len(y.raw)
    except Refused as e:reason=str(e)
    # Support only prioritizes; all actual scored maps later priced.
    Q=[]
    while D:
        k,(n,v)=D.popitem();Q.append((k,n,v))
    del D
    Q.sort(key=lambda x:(-(x[2]-len(x[0])),-x[1],x[0]),reverse=True)
    return Q,dict(complete=reason is None,reason=reason,paired_occurrences=probes,maximal_matches=matches,unique_seeds=len(Q),records=used,oversize_pair_occurrences=too_large)

class CompactOffers:
    """Same iterable (CoreBank,paid,links,copies,support) interface,
    packed until actually requested. Caller need not decode 26k maps.
    """
    def __init__(self,rows):self.rows=tuple(rows)
    def __len__(self):return len(self.rows)
    def __iter__(self):
        for k,*v in self.rows:yield (CoreBank.body(k),*v)
    def __getitem__(self,i):
        if isinstance(i,slice):return CompactOffers(self.rows[i])
        k,*v=self.rows[i];return (CoreBank.body(k),*v)

def acquire(T,W,records,cp_cap):
    """Memory-admitted exact streaming score of compact seed keys.
    Stable map copy tags confine changed frames to actual matching
    raw rule occurrences (including old rule matches on reordering).
    Strong direct AND legacy/stable identity-copy controls remain.
    Retain best single seed immediately, then one paid joint path.
    Any unretained, unscored or unoffered map explicitly unresolved.
    """
    if type(cp_cap)is not int or cp_cap<0:raise ValueError('actual extra map bytes cap')
    identity=CoreBank();oldbase,L0,C0,R0=T.whole(identity,W,records);del oldbase
    base,L,C,R=T.whole(identity,W,records,stable=True)
    if C0!=C:raise ArithmeticError('actual same identity links across lossless layouts')
    direct=T.literal;best=min(direct,L0,L);M=identity;P=list(base);total=L;links=C;copies=R
    def fee(M):return len(M.wire())if M else 0
    # Retained base (3 rows + one mutable ref per frame) and
    # actual maximum changed-frame scratch: I<=N, D<=4N,
    # two expanded map banks each <=2*physical map bytes.
    fixed=4*T.N;reserve=5*T.N+4*cp_cap
    F=RuleFootprints(T,W,records,fixed+reserve)
    pending,rep=seed_offers(T,W,records,cp_cap,fixed+reserve+F.records)
    held=rep['records'];scored=[];accepted=[];reason=None;visited=0;deferred=0;unretained=0;path_records=0;unscored=0
    def trial(X,old,rows,total,links,copies):
        changed=tuple(k for k in X.D.keys()|old.D.keys()if X.D.get(k,())!=old.D.get(k,()))
        I=set();ext=fixed+held+path_records+X.records+old.records
        # Stable identity refs use SAME bytes even if role gains
        # nonmatching rules. Changes can only occur on actual raw
        # match of some old/new rule, whose donor chain may propagate
        # within that frame, hence recompute complete affected frame.
        for k in changed:
            for x in set(X.D.get(k,())+old.D.get(k,())):F.add(x,I,W,records,ext)
        extent=T.records+F.records+ext+len(I)
        if extent+4*len(I)>records:return None
        W.charge(len(I)+len(changed),extent,'actual affected reversible map frames')
        lengths={r:sum(len(a.pre)+len(a.post)+1 for a in A)for r,A in X.D.items()};forecast=sum(T.estimate(i,lengths)for i in I)
        if forecast>max(0,W.cap-W.n):return None
        z=total;c=links;r=copies;D=[]
        for i in sorted(I):
            v,a,b,n=T.encode(i,X,stable=True);p,q,t=rows[i];z+=v-p;c+=a-q;r+=b-t;D.append((i,(v,a,b)))
            W.charge(n,extent+4*len(D),'actual affected reversible input score')
        return z,c,r,D
    def record_path(X,z,c,r):
        nonlocal path_records
        q=X.wire();n=len(q)+4
        # Keep current best always as M; intermediate path receipts
        # optional under actual named resource. Never lose verified seed.
        if T.records+F.records+fixed+held+path_records+n+reserve<=records:
            accepted.append((q,z,c,r));path_records+=n
    active=False
    try:
        while pending:
            k,n,v=pending.pop();held-=len(k)+4;active=True
            X=CoreBank.body(k);f=fee(X)
            Z=trial(X,identity,base,L,C,R)
            if Z is None:deferred+=1;active=False;continue
            z,c,r,D=Z;visited+=1
            if z+f<best:
                M=X;total=z;links=c;copies=r;best=z+f;P=list(base)
                for i,p in D:P[i]=p
                record_path(M,best,links,copies)
            # Retain compact results for possible joint addition
            # and caller answer-topology proposal iff actual space.
            cost=len(k)+6
            if T.records+F.records+fixed+held+path_records+cost+reserve<=records:
                scored.append((k,z+f,c,r,n));held+=cost
            else:unretained+=1
            active=False
        # Sort same compact score entries in-place; no expanded bank
        # dictionary or a second retained list. One paid union route.
        scored.sort(key=lambda x:(x[1],-x[2],len(x[0]),x[0]))
        for k,p,c,r,n in scored:
            X=CoreBank.body(k);Y=M.union(X);f=fee(Y)
            if Y.rules==M.rules or f>cp_cap:continue
            Z=trial(Y,M,P,total,links,copies)
            if Z is None:deferred+=1;continue
            z,c,r,D=Z
            if z+f<best:
                M=Y;total=z;links=c;copies=r;best=z+f
                for i,p in D:P[i]=p
                record_path(M,best,links,copies)
    except Refused as e:reason=str(e);unscored=len(pending)+int(active)
    # Drop unresolved compact seed keys before full verification.
    del pending
    index_route,index_records=F.route,F.records;del F,base,P
    retained=sum(len(k)+6 for k,z,c,r,n in scored)+path_records
    verified=False
    if M:
        try:
            _,z,c,r=T.whole(M,W,max(0,records-retained),True,True)
            if (z,c,r)!=(total,links,copies):raise ArithmeticError('actual affected/full input score disagreement')
            verified=True
        except Refused as e:
            if reason is None:reason=str(e)
    path=tuple((CoreBank.body(k),z,c,r)for k,z,c,r in accepted)
    return M,path,CompactOffers(scored),dict(seed=rep,ranked=visited,complete=reason is None and rep['complete'] and not(deferred or unretained),
        reason=reason,deferred=deferred,unretained=unretained,unscored=unscored,full_roundtrip=verified,footprint_route=index_route,footprint_records=index_records,
        direct_bytes=direct,identity_copy_bytes=min(L0,L),legacy_identity_copy_bytes=L0,stable_identity_copy_bytes=L,
        identity_links=C,identity_copies=R0 if L0<=L else R,map_bytes=fee(M),paid_input_bytes=best,input_gain_bytes=min(direct,L0,L)-best,
        links=links,copies=copies if M else (0 if direct<=min(L0,L) else R0 if L0<=L else R),scope='input-only complete frame conditional reconstruction; stable exact rule-match affected replay; compact maximal-span offers; no answer/semantic exclusion')

