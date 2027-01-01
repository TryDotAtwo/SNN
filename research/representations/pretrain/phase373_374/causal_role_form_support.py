"""Whole-source support upper for ALL ordered variable-arity SRP1
role selections in the actual CSF prior donor-pair renderer.

Each prior completed nonfinal body uses its actual atom dictionary AT
BIRTH, same causal Registry as CSF. Relax role labels/control entirely:
any ordered nonoverlapping subset of actual atom occurrences in each
form and identity donor; pair equal count, raw form gaps retained.
Actual valid complete target must share form terminator. No target-
derived dictionary, no retroactive parse, no arbitrary arity cutoff.

Cheap union-identity support relaxation first. Exact single-identity
donor support compresses 3-tape existence to (form pos,target pos)
storing ONLY minimum feasible right donor position (earlier dominates
under arbitrary silent skips). Neither route enumerates descriptor
paths. Positive relaxed support is NOT an actual learned SRP1 hit.
Refusal unknown, never proved absent. No source run in this module.
"""
from dataclasses import dataclass
from bisect import bisect_left
from latent_rule_provenance import Arena
from joint_latent_parse import Refused
from causal_maximal_atoms import Registry
from causal_role_form_dag import Delimiters

def _words(x):return (x.bit_length()+63)//64

@dataclass(frozen=True)
class Form:
    body:bytes
    ends:tuple # actual donor matched atom end positions by start
    term:tuple

@dataclass(frozen=True)
class Identity:
    starts:tuple # actual (raw atom bytes,sorted prior occurrence starts)

@dataclass(frozen=True)
class Result:
    active:bool
    possible:object # False proved absent; True relaxation possible; None unknown
    coarse:object
    exact:bool # complete single-donor relaxed support decision (or trivial)
    direct:bool
    forms:int
    identities:int
    pairs:int
    refusal:object=None

def _snapshot(B,w,term,H):
    L=B.L;T=Arena(L)
    try:
        T.add(len(w)+1);E=[set()for _ in range(len(w)+1)];I={};matches=0
        for a,i in B.matches(w,0):
            L.charge();v=B.atoms[a][1];j=i+len(v);matches+=1
            if j not in E[i]:T.add(1);E[i].add(j)
            if v not in I:T.add(3+len(v));I[v]=set()
            if i not in I[v]:T.add(1);I[v].add(i)
        H.add(5+len(w)+len(E)+sum(map(len,E))+sum(3+len(v)+len(q)for v,q in I.items()))
        f=Form(w,tuple(tuple(sorted(q))for q in E),term);y=Identity(tuple((v,tuple(sorted(q)))for v,q in sorted(I.items())))
        return f,y,matches
    finally:T.close()

def _target(B,w,values,H):
    H.add(len(w)+1);T=[set()for _ in range(len(w)+1)];count=0
    for a,i in B.matches(w,0):
        v=B.atoms[a][1];B.L.charge()
        if v in values and v not in T[i]:H.add(1);T[i].add(v);count+=1
    return tuple(tuple(sorted(q))for q in T),count

def _coarse_bits(X,w,T,L,H):
    m=len(X.body);n=len(w);H.add(m+1+n+1);R=[0]*(m+1);R[0]=1;H.add(1);E=[];C={}
    for i,U in enumerate(T):
        z=0
        for v in U:z|=1<<(i+len(v));L.charge()
        H.add(_words(z));E.append(z)
    for i,b in enumerate(w):
        old=C.get(b,0);z=old|(1<<i);H.add(_words(z)-_words(old)+(0 if b in C else 1));C[b]=z;L.charge()
    def put(i,z):
        if z:
            old=R[i];u=old|z;H.add(_words(u)-_words(old));R[i]=u;L.charge()
    for i,b in enumerate(X.body):
        x=R[i]
        if not x:continue
        put(i+1,(x&C.get(b,0))<<1)
        if X.ends[i]:
            z=0;q=x
            while q:
                k=q&-q;q-=k;z|=E[k.bit_length()-1];L.charge()
            for j in X.ends[i]:put(j,z)
        H.drop(_words(x));R[i]=0;L.charge()
    return bool((R[m]>>n)&1)

def _coarse_sparse(X,w,T,L,H):
    m=len(X.body);n=len(w);H.add(m+2);R=[set()for _ in range(m+1)];R[0].add(0)
    def put(i,k):
        D=R[i];L.charge()
        if k not in D:H.add(1);D.add(k)
    for i,b in enumerate(X.body):
        D=R[i]
        for k in D:
            L.charge()
            if k<n and b==w[k]:put(i+1,k+1)
            if X.ends[i]:
                for v in T[k]:
                    for j in X.ends[i]:put(j,k+len(v))
        H.drop(len(D));D.clear()
    return n in R[m]

def coarse(X,w,T,L):
    H=Arena(L)
    try:
        # Actual target bit extent, not a chosen length cutoff.
        cap=getattr(L,"bits",None)
        if cap is None or len(w)+1<=cap:
            try:return _coarse_bits(X,w,T,L,H)
            except(Refused,MemoryError):H.close();H=Arena(L)
        return _coarse_sparse(X,w,T,L,H)
    finally:H.close()

def _entries(Y,T,L,H):
    H.add(len(T)+len(Y.starts));D=dict(Y.starts);V=[]
    for k,U in enumerate(T):
        R=[]
        for v in U:
            L.charge()
            if v in D:H.add(3);R.append((k+len(v),len(v),D[v]))
        V.append(tuple(R))
    return tuple(V)

def exact(X,Y,w,T,L):
    """One actual prior donor pair, all variable-arity role selections
    relaxed. min feasible right position is sufficient for existence."""
    m=len(X.body);n=len(w);H=Arena(L)
    try:
        E=_entries(Y,T,L,H)
        if not any(E):return X.body==w
        H.add(m+3);R=[{}for _ in range(m+1)];R[0][0]=0
        def put(i,k,j):
            D=R[i];p=D.get(k);L.charge()
            if p is None:H.add(2);D[k]=j
            elif j<p:D[k]=j
        for i,b in enumerate(X.body):
            D=R[i]
            for k,j in D.items():
                L.charge()
                if k<n and b==w[k]:put(i+1,k+1,j)
                if X.ends[i]:
                    for h,width,S in E[k]:
                        L.charge(max(1,len(S).bit_length()));q=bisect_left(S,j)
                        if q<len(S):
                            a=S[q]+width
                            for v in X.ends[i]:put(v,h,a)
            H.drop(2*len(D));D.clear()
        return n in R[m]
    finally:H.close()

class SupportEngine:
    """Owner supplies actual complete causal source event chronology.
    No likelihood/donor labels needed. Coarse mode may retain extra
    possible events; exact/auto refine only coarse-possible forms.
    Auto refusal preserves a safe unknown, never false absence.
    target(E) does not mutate chronology or counts; owner may record(r)
    then commit(E) separately to retain known current proof if commit
    later refuses. step(E) combines them, fail-stop on commit failure."""
    def __init__(self,delimiters,L,source_token,*,mode="auto",owner_certified=False):
        if owner_certified is not True or source_token is None or mode not in("auto","exact","coarse"):raise ValueError("actual causal source support owner")
        self.L=L;self.token=source_token;self.mode=mode;self.valid=False;self.D=None;self.R=None;self.H=None;self.epoch=0;self.stats=dict(events=0,commits=0,prior_donors=0,atoms_born=0,atom_occurrences=0,coarse_form_checks=0,exact_pair_checks=0,active=0,inactive=0,proved_absent=0,possible=0,unknown=0,direct=0,coarse_rejected=0,exact_rejected=0,peak_form_geometries=0,peak_identity_geometries=0)
        try:
            self.D=Delimiters(delimiters,L);self.R=Registry(L,source_token,owner_certified=True);self._clear(True);self.valid=True
        except BaseException:self.close();raise
    def _clear(self,initial=False):
        if not initial:self.H.close();self.R.reset();self.epoch+=1
        self.H=Arena(self.L);self.F={};self.Y={};self.values=set();self.count=0;self.frame=None;self.ordinal=0
    def close(self):
        self.valid=False
        if self.H is not None:self.H.close();self.H=None
        if self.R is not None:self.R.close();self.R=None
        if self.D is not None:self.D.close();self.D=None
        if hasattr(self,"F"):self.F.clear();self.Y.clear();self.values.clear()
    def __enter__(self):
        if not self.valid:raise ValueError("actual live source support")
        return self
    def __exit__(self,*_):self.close()
    def _event(self,E):
        if not self.valid or type(E.body)is not bytes or type(E.final)is not bool or type(E.reset)is not bool or E.final!=E.reset or type(E.ordinal)is not int or E.ordinal!=self.ordinal or self.frame is not None and E.frame!=self.frame:raise ValueError("actual complete causal source event chronology")
        if not self.D.accept(E.body,E.final,E.delimiter)or tuple(E.word)!=(*E.body,*self.D.term(E.final,E.delimiter)):raise ValueError("actual first-cut/STOP target event")
    def _target(self,E):
        L=self.L;H=Arena(L);p=0;c=None;F0=self.F.get((E.final,E.delimiter),());nf=len(F0);ny=len(self.Y)
        if not self.count:return Result(False,False,False,True,False,nf,ny,0)
        if not F0:return Result(True,False,False,True,False,nf,ny,0)
        try:
            for X in F0:
                L.charge(1+len(X.body))
                if X.body==E.body:return Result(True,True,True,True,True,nf,ny,0)
            with self.R.bank()as B:T,_=_target(B,E.body,self.values,H)
            L.charge(len(T))
            if not any(T):return Result(True,False,False,True,False,nf,ny,0)
            P=[]
            for X in F0:
                L.charge(1+len(X.ends))
                if not any(X.ends):continue
                self.stats["coarse_form_checks"]+=1
                if coarse(X,E.body,T,L):H.add(1);P.append(X)
            c=bool(P)
            if not c:return Result(True,False,False,True,False,nf,ny,0)
            if self.mode=="coarse":return Result(True,True,True,False,False,nf,ny,0)
            # Identical actual support geometry merged, multiplicity
            # irrelevant for existence. No prior pair Cartesian list.
            for Y in self.Y:
                if not Y.starts:continue
                for X in P:
                    p+=1;self.stats["exact_pair_checks"]+=1
                    if exact(X,Y,E.body,T,L):return Result(True,True,True,True,False,nf,ny,p)
            return Result(True,False,True,True,False,nf,ny,p)
        except(Refused,MemoryError)as e:
            if not self.R.valid:self.valid=False;raise
            return Result(True,None,c,False,False,nf,ny,p,str(e))
        finally:H.close()
    def target(self,E):
        self._event(E);return self._target(E)
    def _commit(self,E):
        self.frame=E.frame
        if E.reset:self._clear()
        else:
            H=Arena(self.L)
            try:
                with self.R.bank()as B:f,y,n=_snapshot(B,E.body,(E.final,E.delimiter),H)
                D=self.F.get(f.term)
                if D is None:self.H.add(2);D={};self.F[f.term]=D
                if f not in D:self.H.add(4+len(f.body)+len(f.ends)+sum(map(len,f.ends)));D[f]=None
                if y not in self.Y:
                    self.H.add(3+sum(3+len(v)+len(q)for v,q in y.starts));self.Y[y]=None
                    for v,q in y.starts:
                        if v not in self.values:self.H.add(1+len(v));self.values.add(v)
                self.stats["atom_occurrences"]+=n
                self.stats["atoms_born"]+=self.R.commit(0,E.body)
                self.count+=1;self.ordinal+=1;self.stats["prior_donors"]+=1
                self.stats["peak_form_geometries"]=max(self.stats["peak_form_geometries"],sum(map(len,self.F.values())))
                self.stats["peak_identity_geometries"]=max(self.stats["peak_identity_geometries"],len(self.Y))
            finally:H.close()
        self.stats["commits"]+=1
    def commit(self,E):
        self._event(E)
        try:self._commit(E)
        except BaseException:self.valid=False;raise
    def record(self,r):
        S=self.stats;S["events"]+=1
        if not r.active:S["inactive"]+=1;return
        S["active"]+=1
        if r.possible is None:S["unknown"]+=1
        elif r.possible:S["possible"]+=1
        else:
            S["proved_absent"]+=1
            if r.coarse is False:S["coarse_rejected"]+=1
            elif r.exact:S["exact_rejected"]+=1
        S["direct"]+=r.direct
    def step(self,E):
        self._event(E);r=self._target(E);self.record(r)
        try:self._commit(E)
        except BaseException:self.valid=False;raise
        return r
    def receipt(self):
        return dict(self.stats,scope="same actual causal CSF donor dictionary/renderer; any ordered nonoverlap hole role/arity, no arbitrary new renderer",mode=self.mode,live=self.valid,named=self.L.receipt())

