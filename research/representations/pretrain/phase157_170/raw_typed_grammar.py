"""Input-only raw grammar and typed relational computation schedule.
No task-specific tokens, predicates, proof/answer labels or data.
Actual learned token boundaries + arbitrary anchor/capture templates.
Graph operations are unknown typed effects, public scopes/joins only.
"""
from dataclasses import dataclass
from collections import Counter,defaultdict
from itertools import combinations
from causal_native_package import u,blob,Reader as Code,finish,index
from predictive_state_operations import Refused
from pretrain_architecture_raw_tok_20261231 import Tok
from raw_typed_core import CoreBank

@dataclass(frozen=True)
class Template:
    anchors:tuple
    namespaces:tuple=()
    def __post_init__(self):
        A=tuple(self.anchors);K=tuple(self.namespaces)if self.namespaces else (0,)*(len(A)-1)
        if not A or any(type(x)is not bytes for x in A)or any(not x for x in A[1:-1])or len(K)!=len(A)-1 or any(x is not None and(type(x)is not int or x<0)for x in K):
            raise ValueError('actual anchored variable-arity template')
        object.__setattr__(self,'anchors',A);object.__setattr__(self,'namespaces',K)
    def wire(self):
        return u(len(self.anchors))+b''.join(blob(x)for x in self.anchors)+b''.join(u(0 if x is None else x+1)for x in self.namespaces)
    @classmethod
    def read(cls,w):
        R=Code(w);A=tuple(R.blob()for _ in range(R.uint()));K=tuple((x-1 if x else None)for x in(R.uint()for _ in range(len(A)-1)));X=cls(A,K);finish(R,X.wire());return X
    def match(self,w):
        A=self.anchors;k=len(A)
        if k==1:return ()if w==A[0]else None
        if not w.startswith(A[0])or not w.endswith(A[-1]):return None
        p=len(A[0]);z=len(w)-len(A[-1])
        if p>z:return None
        out=[]
        for a in A[1:-1]:
            i=w.find(a,p,z)
            if i<0:return None
            out.append(w[p:i]);p=i+len(a)
        out.append(w[p:z]);return tuple(out)
    def expand(self,V):
        V=tuple(V)
        if len(V)!=len(self.anchors)-1:raise ValueError('actual capture count')
        return b''.join(a+v for a,v in zip(self.anchors,V))+self.anchors[-1]
    @property
    def literal(self):return sum(map(len,self.anchors))
ANY=Template((b'',b''))

class Grammar:
    """Actual decoded raw input parser. Tokenizer learned input-only or
    byte identity. Delimiter sets actual token values. Every raw block
    encoded reconstructibly; matching template selected by shortest
    actual block encoding (tie canonical wire), no answer-dependent
    parse. Universal exact literal capture fallback.
    """
    def __init__(self,tok,source_delims=(),query_delims=(),templates=()):
        if not isinstance(tok,Tok):raise ValueError('actual input tokenizer')
        self.tok=tok
        def D(A):
            A=tuple(sorted(set(A)))
            if any(type(i)is not int or not 0<=i<len(tok.words)for i in A):raise ValueError('actual raw delimiter token')
            return A
        self.source_delims=D(source_delims);self.query_delims=D(query_delims)
        T=tuple(sorted(set(templates)-{ANY},key=Template.wire))
        if any(not isinstance(x,Template)for x in T):raise ValueError('actual raw template bank')
        self.templates=(ANY,)+T
    def wire(self):
        return b'GRA1'+blob(self.tok.pack())+u(len(self.source_delims))+b''.join(map(u,self.source_delims))+u(len(self.query_delims))+b''.join(map(u,self.query_delims))+u(len(self.templates)-1)+b''.join(blob(x.wire())for x in self.templates[1:])
    @classmethod
    def read(cls,w):
        R=Code(w)
        if R.raw(4)!=b'GRA1':raise ValueError('actual raw grammar')
        t=Tok.unpack(R.blob());A=tuple(R.uint()for _ in range(R.uint()));B=tuple(R.uint()for _ in range(R.uint()));T=tuple(Template.read(R.blob())for _ in range(R.uint()))
        X=cls(t,A,B,T);finish(R,X.wire());return X
    def blocks(self,w,query=False):
        if type(w)is not bytes:raise ValueError('actual raw field')
        A=self.query_delims if query else self.source_delims;D={t:i+1 for i,t in enumerate(A)}
        p=0
        for a,b,k in self.tok.spans(w):
            if k in D:yield w[p:a],D[k];p=b
        yield w[p:],0
    def parse(self,w):
        best=None
        for i,T in enumerate(self.templates):
            V=T.match(w)
            if V is None:continue
            z=u(i)+b''.join(blob(v)for v in V);k=(len(z),z)
            if best is None or k<best[0]:best=(k,i,V)
        if best is None:raise ArithmeticError('actual universal literal capture')
        _,i,V=best
        if self.templates[i].expand(V)!=w:raise ArithmeticError('actual raw capture round trip')
        return i,V
    def input_wire(self,w,query=False):
        A=tuple(self.blocks(w,query));z=u(len(A))
        for b,d in A:
            i,V=self.parse(b);z+=u(i)+b''.join(blob(v)for v in V)+u(d)
        return z
    def input_read(self,w,query=False):
        R=Code(w);D=self.query_delims if query else self.source_delims;A=[];n=R.uint()
        for i in range(n):
            T=self.templates[index(R.uint(),len(self.templates))];V=tuple(R.blob()for _ in T.namespaces);j=R.uint()
            A.append(T.expand(V))
            if i+1==n:
                if j:raise ValueError('actual external field end')
            else:
                if not 1<=j<=len(D):raise ValueError('actual raw delimiter index')
                A.append(self.tok.words[D[j-1]])
        z=b''.join(A);finish(R,self.input_wire(z,query));return z

def delimiter_offers(fields,tok,W):
    """Actual input-only token occurrence support priority. All observed
    single delimiters plus no split; arbitrary sets supported by CP.
    No source answer use, no claim exclusion of other segmenters.
    Caller can offer arbitrary learned delimiter sets."""
    C=Counter()
    for source,query in fields:
        for w in (source,query):
            A=tok.ids(w);C.update(A);W.charge(len(A),kind='actual input-only delimiter inventory')
    yield ()
    for i,n in sorted(C.items(),key=lambda x:(-x[1],x[0])):yield (i,)

def consensus_template(A,tok):
    """Actual position consensus of equal-token-length blocks; None
    positions become capture gaps. General LCS alignment alternative."""
    B=[];p=0
    while p<len(A):
        if A[p] is None:
            if not B:B.append(b'')
            p+=1;continue
        q=p
        while q<len(A)and A[q]is not None:q+=1
        B.append(b''.join(tok.words[i]for i in A[p:q]));p=q
    if A and A[-1]is None:B.append(b'')
    return Template(tuple(B))if B else ANY

def lcs_template(A,B,tok,W,records):
    """General actual unordered pair alignment using complete LCS.
    Earliest deterministic tie, exact matched literal runs; no fixed
    variable count. Source template proposal, not semantic alignment."""
    n,m=len(A),len(B)
    if (n+1)*(m+1)>records:raise Refused('actual raw alignment cells')
    W.charge((n+1)*(m+1),(n+1)*(m+1),'actual raw anchor alignment')
    D=[[0]*(m+1)for _ in range(n+1)]
    for i in range(n-1,-1,-1):
        for j in range(m-1,-1,-1):
            D[i][j]=1+D[i+1][j+1]if A[i]==B[j]else max(D[i+1][j],D[i][j+1])
    M=[];i=j=0
    while i<n and j<m:
        if A[i]==B[j]and D[i][j]==1+D[i+1][j+1]:
            M.append((i,j,A[i]));i+=1;j+=1
        elif D[i+1][j]>=D[i][j+1]:i+=1
        else:j+=1
    if not M:return ANY
    X=[]
    if M[0][:2]!=(0,0):X.append(b'')
    p=0
    while p<len(M):
        q=p+1
        while q<len(M)and M[q][0]==M[q-1][0]+1 and M[q][1]==M[q-1][1]+1:q+=1
        X.append(b''.join(tok.words[M[i][2]]for i in range(p,q)));p=q
    if M[-1][:2]!=(n-1,m-1):X.append(b'')
    return Template(tuple(X))

def template_offers(blocks,tok,W,records):
    """Actual reusable consensus groups keyed by each observed
    (token length,position,literal token). No hand-chosen anchors.
    General all shared-token pair LCS if actual named forecast fits;
    otherwise explicit unoffered route. Every result actual grammar."""
    C=Counter(blocks);D={};N={};B=[];P=defaultdict(list);T=set();used=0
    for w,n in C.items():
        A=tuple(tok.ids(w));B.append(A)
        if n>1:T.add(Template((w,)))
        for v in set(A):P[v].append(len(B)-1)
        for j,x in enumerate(A):
            k=len(A),j,x
            if k not in D:D[k]=A;N[k]=n;used+=len(A)+4
            else:
                D[k]=tuple(a if a==b else None for a,b in zip(D[k],A));N[k]+=n
            if used>records:raise Refused('actual raw template consensus records')
            W.charge(len(A)+1,used,'actual input structural consensus')
    for k,A in D.items():
        if N[k]>1:
            x=consensus_template(A,tok)
            if x!=ANY:T.add(x)
    del D,N
    forecast=sum(len(A)*(len(A)-1)//2 for A in P.values())
    # Pair incidence count is a safe work proxy; LCS cells separately
    # charged from actual encountered pairs. Not a semantic exclusion.
    route='consensus only; general LCS deferred'
    if forecast<=min(records,max(0,W.cap-W.n)):
        seen=set();route='complete offered shared-token LCS'
        try:
            for A in P.values():
                for i,j in combinations(A,2):
                    if (i,j)in seen:continue
                    seen.add((i,j))
                    if len(seen)>records:raise Refused('actual raw alignment pair records')
                    q=lcs_template(B[i],B[j],tok,W,records-len(seen))
                    if q!=ANY:T.add(q)
        except Refused:route='partial offered shared-token LCS'
    return tuple(sorted(T,key=Template.wire)),dict(route=route,unique_blocks=len(C),templates=len(T),pair_forecast=forecast)

def acquire_grammar(fields,tok,source_delims,query_delims,W,records,cp_cap):
    """Input-only actual finite template bank proposals. Min block
    code reconstructs raw inputs. Positive input compression path is
    proposal priority, NEVER answer-likelihood exclusion; all actual
    offered templates separately returned for stronger joint search.
    """
    X=tuple(fields);M=Grammar(tok,source_delims,query_delims);C=Counter();sepbytes=0
    for a,b in X:
        for w,q in ((a,False),(b,True)):
            A=tuple(M.blocks(w,q));C.update(z for z,d in A);sepbytes+=len(u(len(A)))+sum(len(u(d))for z,d in A)
            W.charge(len(w)+len(A),len(C),'actual input block inventory')
    T,report=template_offers(C.elements(),tok,W,records)
    def score(M):
        z=len(M.wire())+sepbytes
        for b,n in C.items():
            i,V=M.parse(b);z+=n*(len(u(i))+sum(len(blob(v))for v in V))
            W.charge(len(M.templates)*(len(b)+1),len(C),'actual full raw input code')
        return z
    baseline=score(M);best=baseline;out=[(M,best)];P=[]
    try:
        for t in T:
            A=Grammar(tok,source_delims,query_delims,(t,))
            if len(A.wire())>cp_cap:continue
            P.append((score(A),t.wire(),t))
        for _,_,t in sorted(P):
            A=Grammar(tok,source_delims,query_delims,M.templates+(t,))
            if len(A.wire())>cp_cap:continue
            z=score(A)
            if z<best:M=A;best=z;out.append((M,best))
        report['ranked_complete']=True
    except Refused:report['ranked_complete']=False
    report['input_only_gain_bytes']=baseline-best
    return tuple(out),T,report

# Public typed computation graph. No logical relation or truth
# operation is supplied. Structure is generic relational elimination.
VALUE=0;OP=1;REL=2
@dataclass(frozen=True)
class Record:
    scope:tuple # actual distinct raw captured address identities
    ref:object
class GraphCap(ValueError):pass

def equality_shape(A,B):
    # Exact positional incidence, independent of spelling.
    D={a:i for i,a in enumerate(A)}
    return u(len(A))+u(len(B))+b''.join(u(D[a]+1 if a in D else 0)for a in B)
def _uniq(A):return tuple(dict.fromkeys(A))

class Scheme:
    def __init__(self,grammar,mode,max_nodes,max_scope,value_mode=0,core_map=None):
        # mode0 query only; 1 global source fold; 2 full elimination;
        # 3 actual query-connected component elimination. All priced.
        if not isinstance(grammar,Grammar)or type(mode)is not int or mode not in(0,1,2,3)or type(max_nodes)is not int or max_nodes<1 or type(max_scope)is not int or max_scope<0 or type(value_mode)is not int or value_mode not in(0,1):
            raise ValueError('actual raw computation resource/interface')
        self.G=grammar;self.mode=mode;self.max_nodes=max_nodes;self.max_scope=max_scope;self.value_mode=value_mode
        if core_map is None:core_map=CoreBank()
        if not isinstance(core_map,CoreBank):raise ValueError('actual public capture map')
        self.core_map=core_map.validate(grammar)
    def wire(self):
        z=(b'RSG2'if self.core_map else b'RSG1')+blob(self.G.wire())+bytes((self.mode,self.value_mode))+u(self.max_nodes)+u(self.max_scope)
        return z+(self.core_map.wire()if self.core_map else b'')
    @classmethod
    def read(cls,w):
        R=Code(w);t=R.raw(4)
        if t not in(b'RSG1',b'RSG2'):raise ValueError('actual raw source computation')
        G=Grammar.read(R.blob());m,v=R.raw(2);n,k=R.uint(),R.uint();C=CoreBank.read(R)if t==b'RSG2'else None
        X=cls(G,m,n,k,v,C);finish(R,X.wire());return X
    def graph(self,source,query,emit,W=None):
        """emit.public(sort, actual causal bytes)->ref;
        emit.effect(signature, actual op-context bytes, args,
                    output_sort)->ref;
        returns terminal readout signature, op bytes,args.
        No answer passed. Caller owns frame transaction/reset.
        Structural cap is serialized deterministic FALLBACK law, not
        a fluctuating runtime work refusal."""
        G=self.G;n=0;uid=0
        def charge(k=1,records=0):
            if W is not None:W.charge(k,records,'actual raw typed structural computation')
        def effect(tag,ctx,A):
            nonlocal n
            n+=1
            if n>self.max_nodes:raise GraphCap('actual structural node cap')
            sig=(tag,(REL,)*len(A))if tag in(1,2,3)else(tag,(VALUE,)*len(A))
            # projection includes external eliminated variable's type as
            # last argument, allowing learned lexical dependence or
            # source-induced merging (not a supplied logical rule).
            if tag==2:sig=(tag,tuple([REL]*(len(A)-1)+[VALUE]))
            return emit.effect(sig,ctx,tuple(A),REL)
        def values(i,V,ns):
            A=[]
            for j,w in enumerate(V):
                # Either actual raw capture identity or actual namespace
                # type input. Raw identity remains in public graph keys
                # in BOTH choices; lexical abstraction priced choice.
                if self.value_mode==0:b=b'\0'+blob(w)
                else:b=b'\1'+u(0 if ns[j] is None else ns[j]+1)
                A.append(emit.public(VALUE,b))
            return tuple(A)
        def parse(w,q):
            A=[]
            for b,d in G.blocks(w,q):
                if not b:continue
                i,V=G.parse(b);T=G.templates[i]
                # Role-specific reversible public identity normalizer;
                # raw captures remain in Grammar exact reconstruction.
                # Canonical core is also the actual VALUE port in
                # lexical mode, preserving consistency with projection.
                U=tuple(self.core_map.core((int(q),i,j),v)for j,v in enumerate(V))
                ids=tuple(None if k is None or not v else(k,v)for k,v in zip(T.namespaces,U))
                A.append((i,U,ids,values(i,U,T.namespaces)))
                charge(len(b)+len(V),len(A))
            return tuple(A)
        Q=parse(query,True);qslots=tuple(v for i,V,I,A in Q for v in I);qi=tuple(v for v in qslots if v is not None);qa=tuple(x for i,V,I,A in Q for x in A)
        qdesc=b'Q'+u(len(Q))+b''.join(u(i)+u(len(A))for i,V,I,A in Q)+equality_shape(_uniq(qi),qslots)
        read=lambda r:((4,(REL,)+(VALUE,)*len(qa)),qdesc+equality_shape(r.scope,qslots),(r.ref,*qa))
        if self.mode==0:return ((4,(VALUE,)*len(qa)),qdesc,qa)
        def join(a,b):
            S=_uniq(a.scope+b.scope)
            if len(S)>self.max_scope:raise GraphCap('actual public scope cap')
            z=effect(1,b'J'+equality_shape(a.scope,b.scope),(a.ref,b.ref))
            return Record(S,z)
        def fold(A):
            if not A:return Record((),effect(3,b'E',()))
            # Actual chronological/canonical record order; no
            # associativity assumption on learned operation.
            x=A[0]
            for y in A[1:]:x=join(x,y)
            return x
        R=[];X=parse(source,False);Qset=set(qi)
        if self.mode==3:
            # Determine actual public connected component BEFORE any
            # discarded fact computation; no dead anonymous effects.
            S0=tuple(_uniq(tuple(v for v in I if v is not None))for i,V,I,A in X)
            seen=set(Qset);used=set();changed=True
            while changed:
                changed=False
                for j,S in enumerate(S0):
                    if j not in used and seen.intersection(S):
                        used.add(j);seen.update(S);changed=True
                    charge(1+len(S),len(X)+len(seen))
            X=tuple(r for j,r in enumerate(X)if j in used)
        for i,V,I,A in X:
            S=_uniq(tuple(v for v in I if v is not None))
            if self.mode!=1 and len(S)>self.max_scope:raise GraphCap('actual public fact scope cap')
            ctx=b'F'+u(i)+u(len(I))+b''.join(u(0 if v is None else S.index(v)+1)for v in I)
            R.append(Record(()if self.mode==1 else S,effect(0,ctx,A)))
        if self.mode==1:return read(fold(R))
        while True:
            A=defaultdict(list)
            for j,r in enumerate(R):
                for v in r.scope:
                    if v not in Qset:A[v].append(j)
            if not A:break
            # Actual structural scope union cost, not expected answer.
            def cost(v):
                I=A[v];s=set()
                for i in I:s.update(R[i].scope)
                charge(sum(len(R[i].scope)for i in I),len(R)+len(A)+len(s))
                return len(s)-1,len(I),v
            v=min(A,key=cost);I=A[v];x=fold([R[i]for i in I]);p=x.scope.index(v)
            if self.value_mode==0:b=b'\0'+blob(v[1])
            else:b=b'\1'+u(v[0]+1)
            y=emit.public(VALUE,b)
            z=effect(2,b'P'+u(len(x.scope))+u(p),(x.ref,y));s=x.scope[:p]+x.scope[p+1:]
            cut=set(I);R=[r for i,r in enumerate(R)if i not in cut]+[Record(s,z)]
        return read(fold(R))

def delimiter_profiles(fields,tok,W,records):
    """Actual input-only splitter resource/code preflight. Every
    observed token as delimiter or no split, query kept as separate
    external field (same split/no split both offered). Repeated raw
    block dictionary code is a real input description, not an answer
    upper. Actual consensus work from distinct block token lengths.
    Pareto order without invented weights; general delimiter sets
    remain available to Grammar.
    """
    X=tuple((tuple(tok.ids(a)),tuple(tok.ids(b)))for a,b in fields)
    C=Counter(x for a,b in X for z in(a,b)for x in z);N=sum(C.values())
    W.charge(N,N,'actual reusable raw token field inventory')
    out=[];reason=None
    def split(A,d):
        p=[];result=[]
        for x in A:
            if d is not None and x==d:result.append(tuple(p));p=[]
            else:p.append(x)
        result.append(tuple(p));return result
    try:
        for d in (None,*sorted(C,key=lambda x:(-C[x],x))):
            for qd in ((False,True)if d is not None else(True,)):
                H=Counter();framebytes=0
                for a,b in X:
                    for z,delim in ((a,d),(b,d if qd else None)):
                        B=split(z,delim);H.update(B);framebytes+=len(u(len(B)))+len(B)
                # Actual compact literal dictionary code + refs and
                # external field/block counts. Raw token grammar
                # reconstructs exact bytes, not semantic segmentation.
                A=tuple(sorted(H));code=len(tok.pack())+len(u(0 if d is None else d+1))+1+len(u(len(A)))+framebytes
                code+=sum(len(blob(b''.join(tok.words[v]for v in x)))+H[x]*len(u(i))for i,x in enumerate(A))
                work=sum((len(x)+1)**2 for x in A)
                used=N+sum(len(x)+2 for x in A)+len(out)*6
                if used>records:raise Refused('actual delimiter profile payload')
                W.charge(N+work,used,'actual input-only delimiter/code/work profile')
                out.append(dict(source=()if d is None else(d,),query=()if d is None or not qd else(d,),input_bytes=code,consensus_work=work,blocks=sum(H.values()),unique=len(A)))
    except Refused as e:reason=str(e)
    # Nondominated profile first, all actual completed offers retained.
    def dominated(a):
        return any(b['input_bytes']<=a['input_bytes']and b['consensus_work']<=a['consensus_work']and(b['input_bytes']<a['input_bytes']or b['consensus_work']<a['consensus_work'])for b in out)
    return tuple(sorted(out,key=lambda a:(dominated(a),a['input_bytes'],a['consensus_work'],a['source'],a['query']))),dict(complete=reason is None,reason=reason,scope='actual single-token/input-only profile, arbitrary learned sets unoffered')

