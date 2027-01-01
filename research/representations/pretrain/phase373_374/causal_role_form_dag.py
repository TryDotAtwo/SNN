"""Proper causal source event role/form pair kernel.

Every prior completed body is represented by its ACTUAL SRP1 conditional
lossless descriptor path DAG. Draw a form path and an independent
identity path from prior observed donors (including same donor via
independent path draws). Require equal ordered typed emitted role-set
signature; substitute identity path atom bytes at form holes. The
complete valid rendered-word count measure is normalized globally.
This is a new deterministic posterior-moment generative law, not a
latent parse posterior shared across future emissions.

Exact general synchronized product counts each compatible pair once:
form silent edges emit raw residual; at each form hole consume the
identity path's uniquely positioned silent run and next matching hole;
at form end integrate identity silent-only suffix. First-delimiter DFA
and actual raw prefix automaton enforce valid completed event law.
No materialization of all variable-arity form/identity tuples required.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import defaultdict
from soft_atom_code import Chart
from subspan_role_polynomial import Profile
from subspan_role_program import Model as RoleModel
from identity_form_projection import Projector,Projection
from latent_rule_provenance import Arena
from joint_latent_parse import Refused

STOP=256

class Delimiters:
    """Actual earliest complete delimiter, longest then smallest ID.
    Live states are proper prefixes of actual delimiter words;
    negative transition = completed delimiter, never a live prefix.
    """
    def __init__(self,D,L):
        self.L=L;self.H=Arena(L);self.valid=False
        try:
            D=tuple(D)
            if any(type(i)is not int or i<1 or type(w)is not bytes or not w for i,w in D)or len({i for i,w in D})!=len(D):raise ValueError("actual finite first-delimiter bank")
            self.words=dict(D);P=tuple(sorted({b""}|{w[:n]for i,w in D for n in range(1,len(w))}));M={w:i for i,w in enumerate(P)};self.H.add(sum(1+len(w)for w in P)+256*len(P)+sum(1+len(w)for i,w in D))
            Z=[]
            order=tuple(sorted(D,key=lambda x:(-len(x[1]),x[0])))
            for w in P:
                row=[]
                for b in range(256):
                    L.charge(1+len(order)+len(P));v=w+bytes((b,));q=next((i for i,a in order if v.endswith(a)),None)
                    row.append(-q-1 if q is not None else M[max((p for p in P if v.endswith(p)),key=len)])
                Z.append(tuple(row))
            self.rows=tuple(Z);self.start=M[b""];self.valid=True
        except BaseException:self.close();raise
    def close(self):self.valid=False;self.rows=();self.words={};self.H.close()
    def term(self,final,delimiter):
        if type(final)is not bool or type(delimiter)is not int:raise ValueError("actual event terminator")
        if final:
            if delimiter:raise ValueError("actual exclusive STOP")
            return (STOP,)
        if delimiter not in self.words:raise ValueError("actual delimiter ID")
        return tuple(self.words[delimiter])
    def finish(self,q,final,delimiter):
        if final:return not delimiter
        w=self.words.get(delimiter)
        if w is None:return False
        for i,b in enumerate(w):
            self.L.charge();q=self.rows[q][b]
            if q<0:return i==len(w)-1 and -q-1==delimiter
        return False
    def accept(self,body,final,delimiter):
        q=self.start
        for b in body:
            self.L.charge();q=self.rows[q][b]
            if q<0:return False
        return self.finish(q,final,delimiter)
    def transfer(self,w):
        """Exact body-segment transition monoid on live DFA states."""
        Q=[]
        for q in range(len(self.rows)):
            for b in w:
                self.L.charge();q=self.rows[q][b]
                if q<0:q=-1;break
            Q.append(q)
        return tuple(Q)

@dataclass(frozen=True)
class Arc:
    ident:int
    dest:int
    start:int
    end:int
    sig:object # None silent, else (typed namespace, actual role set)
    mass:tuple
    slot:object=None # optional actual physical SRP (state,row-rule) mark
    probability:object=None # optional exact conditional Fraction
    features:object=None # optional actual pure structural edge features
    atom:object=None # optional physical atom ID, None literal

class Donor:
    """Self-contained immutable actual path DAG; no stale Bank reference.
    Each arc is exact conditional transition under complete observed
    role posterior. Retain raw body span positions, not atom spelling copy.
    """
    def __init__(self,B,role,context,body,final,delimiter,token,A,*,marks=False,exact=False,project=True):
        if not isinstance(role,RoleModel)or type(body)is not bytes or type(final)is not bool or type(delimiter)is not int or B.L is not A.L or type(marks)is not bool or type(exact)is not bool or type(project)is not bool:raise ValueError("actual source donor")
        self.body=body;self.final=final;self.delimiter=delimiter;self.token=token;self.A=A;self.H=Arena(A.L);self.valid=False;self.rows=();self.tail=();self.signatures=frozenset();self.arcs=0;self.projected=None;self.PH=Arena(A.L);self.marks=marks;self.exact=exact or marks
        L=A.L
        try:
            with Chart(B,token,0,body)as C:
                with Profile(C,role,context)as P:
                    I=P.I;n=C.n
                    if P.fast:
                        S=tuple((i,0)for i in range(n+1));back=lambda i,q:C.backward(i)
                        def edges(i,q):
                            for j in range(i+1,n+1):yield j,0,1,C._literal_shift(j-i),None,(0,-1),role.features(C,i,j,None,context)if marks else None,None
                            for e in C.start[i]:yield e.end,0,1,e.shift,(C.ns,role.rows[0].default.roles)if role.rows[0].default.roles else None,(0,-1),role.features(C,e.start,e.end,e.atom,context)if marks else None,e.atom
                    else:
                        S=tuple((i,q)for i,U in enumerate(P.F)for q in sorted(U));back=lambda i,q:P.R[i][q][0]
                        def edges(i,q):
                            for j,r,w,h,X,a,s,atom,occ in P._edges(i,q):
                                yield j,r,w,h,(C.ns,a.roles)if occ is not None and a.roles else None,s,X if marks else None,atom
                    K={x:i for i,x in enumerate(S)};R=[];V=set();self.H.add(3+len(body)+4*len(S));ident=0
                    for i,q in S:
                        U=[];z=0;d=back(i,q)
                        if i<n:
                            for j,r,w,h,sig,slot,features,atom in edges(i,q):
                                L.charge();a=I.mul(I.sh(w,h),back(j,r));z=I.add(z,a);p=I.ratio(a,d);v=A.number(p)
                                extra=(4+len(features)if marks else 0)+((p.numerator.bit_length()+63)//64+(p.denominator.bit_length()+63)//64 if self.exact else 0)
                                self.H.add(7+(len(sig[1])if sig else 0)+extra);U.append(Arc(ident,K[j,r],i,j,sig,v,slot if marks else None,p if self.exact else None,features,atom if self.exact else None));ident+=1
                                if sig is not None:V.add(sig)
                            if z!=d:raise ArithmeticError("actual donor conditional path row sum")
                        R.append(tuple(U))
                    self.rows=tuple(R);self.start=K[0,0];self.signatures=frozenset(V);self.arcs=ident
                    if project:self._project(B,P)
            # Exact probability of no more selected identities.
            T=[A.zero]*len(self.rows)
            for i in reversed(range(len(self.rows))):
                U=self.rows[i]
                T[i]=A.one if not U else A.sum(A.mul(e.mass,T[e.dest])for e in U if e.sig is None)
            self.tail=tuple(T);self.valid=True
        except BaseException:self.close();raise
    def _project(self,B,P):
        # Complete projected output support upper from actual possible
        # non-overlapping selected span/signature sequences. Silent paths
        # merge; no arbitrary role/length threshold. Optional projection
        # failure leaves complete synchronized donor DAG unchanged.
        A=self.A;L=A.L;n=len(self.body);cap=max(0,L.cells-L.live);H=Arena(L)
        try:
            H.add(n+1);E=[set()for _ in range(n+1)]
            for U in self.rows:
                for e in U:
                    if e.sig is not None and (e.end,e.sig)not in E[e.start]:H.add(2+len(e.sig[1]));E[e.start].add((e.end,e.sig))
            D=[1]*(n+1);H.add(n+1)
            for i in reversed(range(n)):
                L.charge(1+len(E[i]));D[i]=min(cap+1,D[i+1]+sum(D[j]for j,s in E[i]))
            # Projection priority/geometry, not a general bound on
            # all intermediate physical-occurrence states (duplicate
            # atom IDs can merge output span/signature).
            quote=D[0]*(len(self.rows)+n+1)*(5+n)
            if quote>cap:return
            F0=defaultdict(dict);I0=defaultdict(dict)
            def put(T,s,k,w,c):
                if s not in T:self.PH.add(2+len(s));T[s]={}
                U=T[s]
                if k not in U:self.PH.add(c);U[k]=A.zero
                U[k]=A.add(U[k],w)
            with Projector(P,Projection(),owner_certified=True)as J:
                with J.collect()as T:
                    z=A.zero
                    for x,p in T.probabilities():
                        w=A.number(p);z=A.add(z,w);s=x.form.signature;g=x.form.gaps;v=tuple(B.atoms[j][1]for j in x.identities)
                        put(F0,s,g,w,3+len(g)+sum(map(len,g)));put(I0,s,v,w,3+len(v)+sum(map(len,v)))
                    if not z[0]<=1<=z[1]:raise ArithmeticError("actual complete role projection normalization")
            self.projected=(dict(F0),dict(I0))
        except Refused:self.PH.close();self.projected=None
        finally:H.close()
    def close(self):self.valid=False;self.rows=();self.tail=();self.signatures=frozenset();self.projected=None;self.PH.close();self.H.close()
    @property
    def zero(self):return self.tail[self.start]
    def segment(self,e):return self.body[e.start:e.end]
    def word(self,D):return (*self.body,*D.term(self.final,self.delimiter))

def _prefix_part(prefix,p,part):
    n=len(prefix);q=min(n,p+len(part));m=q-p
    if any(prefix[p+i]!=part[i]for i in range(m)):return None
    return q

class Product:
    """One immutable ordered form/identity donor pair. Total is formed
    once when that pair becomes causal; later target/prefix queries
    only inspect that actual prior pair. No future target setup.
    """
    def __init__(self,X,Y,D,A):
        if not X.valid or not Y.valid or X.A is not A or Y.A is not A or D.L is not A.L:raise ValueError("actual same prior donor path law")
        if not D.accept(X.body,X.final,X.delimiter):raise ValueError("actual complete prior form donor")
        self.X=X;self.Y=Y;self.D=D;self.A=A;self.term=D.term(X.final,X.delimiter);self.word=X.word(D);self.disjoint=X.signatures.isdisjoint(Y.signatures);self.total=self._mass(())
    def _mass(self,prefix):
        X,Y,D,A=self.X,self.Y,self.D,self.A;L=A.L
        if self.disjoint:
            L.charge(1+len(prefix))
            return A.mul(X.zero,Y.zero)if len(prefix)<=len(self.word)and self.word[:len(prefix)]==prefix else A.zero
        H=Arena(L);C={};cache=True
        try:
            # Named recursion path; optional memo shares actual states.
            # Refused memo growth sheds it, direct exact traversal stays.
            H.add(4*(len(X.rows)+len(Y.rows))+len(prefix))
            M=Arena(L)
            def memo(key,call):
                nonlocal cache
                if cache and key in C:return C[key]
                x=call()
                if cache:
                    try:M.add(6);C[key]=x
                    except Refused:M.close();C.clear();cache=False
                return x
            def emit(body,e,q,p):
                for j in range(e.start,e.end):
                    L.charge();b=body[j]
                    if p<len(prefix):
                        if prefix[p]!=b:return None
                        p+=1
                    q=D.rows[q][b]
                    if q<0:return None
                return q,p
            def form(i,j,q,p):
                def calc():
                    L.charge();U=X.rows[i]
                    if not U:
                        if not Y.tail[j][1]or not D.finish(q,X.final,X.delimiter):return A.zero
                        v=_prefix_part(prefix,p,self.term)
                        return Y.tail[j]if v==len(prefix)else A.zero
                    z=A.zero
                    for e in U:
                        if e.sig is None:
                            b=emit(X.body,e,q,p)
                            v=A.zero if b is None else form(e.dest,j,*b)
                        else:v=match(e,j,q,p)
                        if v[1]:z=A.add(z,A.mul(e.mass,v))
                    return z
                return memo((0,i,j,q,p),calc)
            def match(e,j,q,p):
                def calc():
                    L.charge();z=A.zero
                    for a in Y.rows[j]:
                        if a.sig is None:v=match(e,a.dest,q,p)
                        elif a.sig==e.sig:
                            b=emit(Y.body,a,q,p)
                            v=A.zero if b is None else form(e.dest,a.dest,*b)
                        else:continue
                        if v[1]:z=A.add(z,A.mul(a.mass,v))
                    return z
                return memo((1,e.ident,j,q,p),calc)
            try:return form(X.start,Y.start,D.start,0)
            finally:C.clear();M.close()
        except RecursionError as e:raise Refused("actual synchronized donor path stack")from e
        finally:H.close()
    def mass(self,prefix,*,direct=False):
        p=tuple(prefix)
        if any(type(b)is not int or not 0<=b<=STOP for b in p):raise ValueError("actual raw extended prefix")
        if not p:return self.total
        if direct:return self.total if len(p)<=len(self.word)and self.word[:len(p)]==p else self.A.zero
        return self._mass(p)

