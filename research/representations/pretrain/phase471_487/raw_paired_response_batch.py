"""Exact frozen-query paired answer likelihoods of actual RNS5/RNS6.

One observed query STOP / response START cut. Full old response is
actual pure KReader PPM (verified decoded zero phase2 local gates).
All actual raw/conditioned/segment donor priors frozen at launch.
Score arbitrary given answer strings and swapped controls, no gold
offsets, no update to frozen query state or diagnostic fitting.

A shared byte trie evaluates each old PPM prefix once; COW at actual
branch points only. Donor target-only direct or shared immutable
prefix state trie are exact alternative routes.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from raw_substring_donor import Arena,Exact,Refused,STOP,nat,cells,Cursor as RawCursor,Occurrences
from raw_substring_dynamic_hazard import Dynamic,target as dynamic_target
from raw_boundary_conditioned_reader import RawMixture,RawUnion,ConditionedBranch
from phase453_natural_segment_reader import MultiSpan
from raw_finite_donor_map import StateDonor,state_union
from ppm_cow_branch import Pool,KBranch
from phase416_raw_gate_reader import KReader

class Node:
    def __init__(self):self.child={};self.word=None

class WordTrie:
    def __init__(self,L,words,*,owner_certified=False):
        if owner_certified is not True or type(words)is not tuple or any(type(w)is not bytes for w in words):
            raise ValueError("actual complete supplied raw likelihood targets")
        self.L=L;self.H=Arena(L);self.N=[];self.words=();self.live=False
        try:
            self._new();seen=set();W=[]
            for w in words:
                if w in seen:continue
                self.H.add(2);seen.add(w);W.append(w);j=0
                for y in w:
                    L.charge();k=self.N[j].child.get(y)
                    if k is None:k=self._new();self.H.add(2);self.N[j].child[y]=k
                    j=k
                self.N[j].word=w
            self.words=tuple(W);self.live=True
        except BaseException:self.close();raise
    def _new(self):self.H.add(3);self.N.append(Node());return len(self.N)-1
    def close(self):self.live=False;self.N=[];self.words=();self.H.close()

def ppm_words(P,T,*,branch="copy"):
    """Exact PPM word probabilities on one frozen query cut.
    Unary trie chains mutate one local branch; actual branch points
    fork only touched prefix rows or freeze the current overlay.
    Terminal STOP queried without mutation (no future use required).
    """
    if branch not in("copy","freeze")or not T.live:raise ValueError("actual PPM trie branch policy")
    P.check();A=Exact(T.L);out={};live=set();stack=[];edges=0;forks=0
    def put(q):live.add(q);return q
    def drop(q):q.close();live.discard(q)
    def enter(j,q,z):
        nonlocal edges,forks
        while True:
            N=T.N[j]
            if N.word is not None:out[N.word]=A.mul(z,q.probability(STOP))
            K=tuple(N.child.items())
            if not K:drop(q);return
            if len(K)==1:
                y,j=K[0];z=A.mul(z,q.observe(y));edges+=1;continue
            S=put(q.freeze())if branch=="freeze"else None
            stack.append([q,S,z,K,0]);return
    try:
        if not T.words:return out,dict(edges=0,forks=0)
        enter(0,put(P.fork()),F(1))
        while stack:
            q,S,z,K,i=stack[-1]
            if i==len(K):
                stack.pop()
                if S is not None:drop(S)
                drop(q);continue
            stack[-1][-1]+=1;y,j=K[i]
            C=put(S.fork()if S is not None else q.fork());forks+=1
            w=A.mul(z,C.observe(y));edges+=1;enter(j,C,w)
        if len(out)!=len(T.words):raise AssertionError("actual complete PPM target trie")
        return out,dict(edges=edges,forks=forks)
    finally:
        for q in tuple(live):q.close()

def raw_target(C,w):
    """Pure exact original/conditioned raw donor word mass; caller
    certifies actual untouched response launch, not current prefix."""
    if type(C)in(RawMixture,RawUnion):
        if C.rev:raise ValueError("actual untouched raw union")
        z=F(0)
        for q,p in zip(C.w,C.C):
            if q:z=C.A.add(z,C.A.mul(q,raw_target(p,w)))
        return z
    if type(C)is ConditionedBranch:
        if C.rev or C.p:raise ValueError("actual untouched conditioned branch")
        return C.P.target(w)
    if type(C)is Dynamic:
        if C.revision or type(C.C)is not RawCursor:raise ValueError("actual original dynamic direct pointer launch")
        S=C.C.S;P=C.C.P;O=Occurrences(S,w,owner_certified=True)
        try:return dynamic_target(O,P,C.D,owner_certified=True).mass
        finally:O.close()
    if type(C)is RawCursor:
        if C.depth:raise ValueError("actual untouched raw pointer")
        O=Occurrences(C.S,w,owner_certified=True)
        try:return O.weighted(C.P,C.h).mass
        finally:O.close()
    raise ValueError("actual supported raw response donor ABI")

class RawState:
    """Immutable original raw substring donor prefix state.
    Retain actual compatible physical starts, common decoded hazard
    state/survival. Forced right STOP exact. No old reader mutation."""
    def __init__(self,S,P,H,state,survival,depth,rows,W,*,fixed=None):
        self.S=S;self.P=P;self.H0=H;self.state=state;self.survival=survival;self.depth=depth;self.rows=rows;self.W=W;self.fixed=fixed;self.L=P.L;self.A=A=P.A;self.X=Arena(P.L);self.live=True
        try:
            self.mass=A.div(A.mul(survival,W),P.total)
            self.X.add(5+cells(survival)+cells(W)+cells(self.mass)+(0 if H is None else H.state_cells(state)))
            if rows is not None:self.X.add(sum(3+cells(w)for f,p,w in rows))
        except BaseException:self.close();raise
    def check(self):
        self.P.check()
        if not self.live:raise ValueError("actual live immutable raw prefix state")
    def _iter(self):
        if self.rows is not None:yield from self.rows;return
        for f in range(len(self.S.words)):
            for p,w in self.P.starts(f):yield f,p,w
    def _h(self):
        h=self.fixed if self.H0 is None else self.A.f(self.H0.rate(self.state))
        if not 0<=h<=1:raise ValueError("actual decoded raw STOP hazard")
        return h
    def row(self):
        self.check();A=self.A;h=self._h();t=F(0);R={}
        for f,p,w in self._iter():
            self.L.charge();i=p+self.depth;s=self.S.words[f]
            if i==len(s):t=A.add(t,w)
            elif i<len(s):
                t=A.add(t,A.mul(h,w))
                if h<1:R[s[i]]=A.add(R.get(s[i],F(0)),A.mul(1-h,w))
            else:raise AssertionError("actual compatible raw prefix")
        z=A.div(self.survival,self.P.total);a=A.mul(z,t);B=tuple(sorted((y,A.mul(z,w))for y,w in R.items()if w))
        if a+sum(w for y,w in B)!=self.mass:raise AssertionError("actual raw prefix mass")
        return a,B
    def advance(self,y):
        self.check()
        if not nat(y)or y>=STOP:raise ValueError("actual raw continuing byte")
        A=self.A;h=self._h();R=[];z=F(0)
        for f,p,w in self._iter():
            self.L.charge();i=p+self.depth;s=self.S.words[f]
            if i<len(s)and s[i]==y:R.append((f,p,w));z=A.add(z,w)
        if not z or h==1:raise ValueError("actual positive raw child")
        s=self.state if self.H0 is None else self.H0.advance(self.state,y);hash(s)
        return RawState(self.S,self.P,self.H0,s,A.mul(self.survival,1-h),self.depth+1,tuple(R),z,fixed=self.fixed)
    def close(self):self.live=False;self.rows=();self.X.close()

def raw_state(C,L):
    if type(C)in(RawMixture,RawUnion):
        if C.rev:raise ValueError("actual untouched raw union")
        R=[];W=[]
        for w,p in zip(C.w,C.C):
            if w:R.append(raw_state(p,L));W.append(w)
        return state_union(tuple(R),tuple(W),L,owner_certified=True)
    if type(C)is ConditionedBranch:
        if C.rev or C.p:raise ValueError("actual untouched conditioned branch")
        return C.P.state_donor()
    if type(C)is Dynamic:
        if C.revision or type(C.C)is not RawCursor:raise ValueError("actual original dynamic raw launch")
        S=C.C.S;P=C.C.P;H=C.D
        return StateDonor(lambda:RawState(S,P,H,H.initial,F(1),0,None,P.total),max(map(len,S.words),default=0),owner_certified=True)
    if type(C)is RawCursor:
        if C.depth:raise ValueError("actual untouched raw launch")
        S=C.S;P=C.P;h=C.h
        return StateDonor(lambda:RawState(S,P,None,None,F(1),0,None,P.total,fixed=h),max(map(len,S.words),default=0),owner_certified=True)
    raise ValueError("actual raw donor state ABI")

def donor_words(D,T):
    """Same given answer trie, actual absolute donor prefix states.
    Zero donor mass subtrees need no enumeration. One child lease
    only when actual supplied raw prefix has positive donor mass."""
    out={w:F(0)for w in T.words};live=set();stack=[];visits=0
    def put(x):live.add(x);return x
    def drop(x):x.close();live.discard(x)
    def enter(j,X):
        nonlocal visits
        N=T.N[j];t,R=X.row();visits+=1;Q=dict(R)
        if t+sum(Q.values())!=X.mass:raise AssertionError("actual complete donor prefix")
        if N.word is not None:out[N.word]=t
        K=tuple((y,k,Q[y])for y,k in N.child.items()if Q.get(y))
        if not K:drop(X);return
        stack.append([X,K,0])
    try:
        if T.words:enter(0,put(D.make_root()))
        while stack:
            X,K,i=stack[-1]
            if i==len(K):stack.pop();drop(X);continue
            stack[-1][-1]+=1;y,j,d=K[i];enter(j,put(D.make_child(X,y,d)))
        return out,dict(donor_prefix_rows=visits)
    finally:
        for x in tuple(live):x.close()

@dataclass(frozen=True)
class Score:
    old:F
    donor:F
    mass:F

class ResponsePool:
    """One actual untouched response launch, pure likelihood queries.
    Original query model and its local prior/response donor state
    frozen, PPM branches independent. Caller closes before updating
    or discarding the actual parent model.
    """
    def __init__(self,model,*,owner_certified=False):
        if owner_certified is not True:raise ValueError("actual frozen query response owner")
        B=model.base;O=B.old;R=model.frame;P=model.P
        if not R.live or not B.valid or not O.valid or R.j!=2 or R.offset or P.phase!=2 or P.offset or R.raw or B.raw or O.raw or len(B.prior)!=2 or R.F is not None:
            raise ValueError("actual query STOP / response START")
        if O.A[2]or O.old_mass!=1 or O.donors or O.gate.default.get(2,0)or any(r for (j,k),r in O.gate.over.items()if j==2):
            raise ValueError("actual pure response PPM contract")
        self.F=model;self.B=B;self.L=R.L;self.A=Exact(R.L);self.span=B.span;self.live=True
        if type(P)is KBranch:self.pp=P.freeze()
        elif type(P)is KReader:self.pp=Pool(P,self.L,owner_certified=True)
        else:raise ValueError("actual supported PPM owner")
        try:
            S=self.span
            if S is None:self.a=F(1);self.raw=None;self.seg=None;self.b=self.c=F(0)
            elif type(S)is MultiSpan:
                self.a=S.a;self.b=S.b;self.c=S.c;self.raw=S.raw;self.seg=S.plan
                if not self.raw or S.seg is None or S.seg.mass!=1:raise ValueError("actual untouched raw/segment launch")
            else:
                self.a=S.a;self.b=1-S.a;self.c=F(0);self.raw=S.C;self.seg=None
                if self.raw is None and self.b:raise ValueError("actual untouched raw donor launch")
            if not self.a>0 or self.a+self.b+self.c!=1:raise ValueError("actual proper response mixture")
        except BaseException:self.close();raise
    def check(self):
        if not self.live:raise ValueError("actual live response pool")
        self.pp.check();R=self.F.frame
        if not R.live or R.j!=2 or R.offset or self.B.span is not self.span:
            raise ValueError("actual unchanged frozen response launch")
    def _direct(self,w):
        z=F(0)
        if self.b:z=self.A.add(z,self.A.mul(self.b,raw_target(self.raw,w)))
        if self.c:z=self.A.add(z,self.A.mul(self.c,self.seg.target(w)))
        return self.A.div(z,1-self.a)if self.a<1 else F(0)
    def _state(self):
        D=[];W=[]
        if self.b:D.append(raw_state(self.raw,self.L));W.append(self.b)
        if self.c:D.append(self.seg.state_donor());W.append(self.c)
        return state_union(tuple(D),tuple(W),self.L,owner_certified=True)
    def score(self,w):
        self.check();b=self.pp.word(w);d=self._direct(w)
        return Score(b,d,self.A.add(self.A.mul(self.a,b),self.A.mul(1-self.a,d)))
    def score_many(self,words,*,branch="copy",donor="direct",fallback=False):
        self.check()
        if donor not in("direct","trie")or type(fallback)is not bool:raise ValueError("actual same-law batch donor route")
        T=WordTrie(self.L,words,owner_certified=True)
        try:
            B,stats=ppm_words(self.pp,T,branch=branch);D={};r={}
            if donor=="trie"and self.a<1:
                try:D,r=donor_words(self._state(),T)
                except Refused:
                    if not fallback:raise
                    donor="direct"
            if donor=="direct"or self.a==1:D={w:self._direct(w)for w in T.words}
            A=self.A
            Q={w:Score(B[w],D[w],A.add(A.mul(self.a,B[w]),A.mul(1-self.a,D[w])))for w in T.words}
            return Q,dict(stats,**r,answer_trie_nodes=len(T.N),distinct_words=len(T.words),donor_route=donor)
        finally:T.close()
    def close(self):
        if not self.live:return
        self.live=False;self.pp.close()


